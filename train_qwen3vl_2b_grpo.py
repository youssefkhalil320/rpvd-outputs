#!/usr/bin/env python3
"""GRPO for Qwen3-VL-2B drug-name reading on real prescriptions, rewarded through the search pipeline.

Starting point: a real-SFT adapter, merged into the base weights once (saved under
{output-dir}/sft_merged, which is also the --model for later prediction). A fresh LoRA is trained on
top, so the KL reference is exactly the SFT model (the merged weights with the adapter disabled).

Per training image: sample --group answers at --temperature (top_p=1, top_k=0, so the sampled
distribution is the policy's), score each with rl_reward.image_reward, normalise rewards within the
group, and take a policy-gradient step with a k3 KL penalty to the SFT reference (single update per
sample, token-level loss averaged over the group's tokens). Every --eval-every images the same dev
pipeline as SFT (train_qwen3vl_2b_fulltext.run_dev_pipeline) is run and the adapter saved;
choose the checkpoint by dev post-search F1 in {output-dir}/dev_eval/summary.json.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
import random
import statistics
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, Qwen3VLForConditionalGeneration

from postprocess_predictions import load_lexicon
from rl_reward import image_reward
from train_qwen3vl_2b_fulltext import FULLTEXT_PROMPT, load_dotenv, load_real_split, run_dev_pipeline

LANGUAGE_TARGETS = (
    r"model\.language_model\.layers\.\d+\."
    r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
    parser.add_argument("--sft-adapter", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split-file", type=Path,
                        default=Path("normalized_gold_v1/real_train_dev_test_split_v2.json"))
    parser.add_argument("--annotations", type=Path,
                        default=Path("normalized_gold_v1/merged_normalized_gold_annotations.json"))
    parser.add_argument("--lexicon", type=Path, default=Path("egy_drugs_db.txt"))
    parser.add_argument("--snap-threshold", type=float, default=0.4)
    parser.add_argument("--name-match", choices=("strict", "canonical"), default="strict",
                        help="Name matching used by the reward and the dev pipeline evaluation.")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--group", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--images-per-step", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--beta", type=float, default=0.04, help="KL weight to the SFT reference")
    parser.add_argument("--reward-wrong-drug-penalty", type=float, default=0.0)
    parser.add_argument("--reward-miss-penalty", type=float, default=0.0)
    parser.add_argument("--set-reward-weight", type=float, default=0.0,
                        help="Add weight * each answer's leave-one-out contribution to the decision stage's page F1 "
                             "(set_reward.py); 0 = the standard per-answer reward")
    parser.add_argument("--set-credit", choices=("loo", "shapley"), default="loo",
                        help="Leave-one-out or Monte-Carlo Shapley credit for the set reward")
    parser.add_argument("--set-model", type=Path, default=Path("outputs/novel/set_reward/selector.json"),
                        help="Keep/drop model for the set reward, fitted on cross-fitted train slots (set_reward.py fit)")
    parser.add_argument("--reward-mode", choices=("lexicon", "raw"), default="lexicon",
                        help="raw = control reward judged on the model's own lines, before any lexicon step")
    parser.add_argument("--diversity-bonus", type=float, default=0.0,
                        help="Rarity bonus: each sample gets bonus * sum over gold drugs it reads exactly of "
                             "1/(number of group samples reading that drug), divided by the number of gold drugs. "
                             "Rewards the group for covering more distinct drugs (keeps pass@k for large k).")
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--vision-lora-blocks", type=int, default=0,
                        help="Also put the RL LoRA on the last N vision-encoder blocks.")
    parser.add_argument("--eval-every", type=int, default=245, help="training images between dev evaluations")
    parser.add_argument("--skip-initial-eval", action="store_true")
    parser.add_argument("--merged-dir", type=Path,
                        help="Existing merged SFT model to reuse (default: {output-dir}/sft_merged, built if missing)")
    parser.add_argument("--init-rl-adapter", type=Path,
                        help="Continue from a saved RL adapter instead of a fresh LoRA (optimizer state restarts)")
    parser.add_argument("--start-seen", type=int, default=0,
                        help="Images already trained on when continuing; offsets image counts and epoch shuffles")
    parser.add_argument("--limit-train", type=int, default=0)
    parser.add_argument("--limit-dev", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--wandb-project", default="prescriptions-qwen3vl-grpo")
    parser.add_argument("--wandb-run-name", default="qwen3vl-2b-grpo")
    return parser.parse_args()


def rarity_bonus(rewards) -> list[float]:
    """Per sample: sum over the gold drugs it reads exactly of 1 / (number of samples in the group reading that
    drug), divided by the page's number of gold drugs. Invalid answers (empty hit_set) get 0."""
    counts = Counter(g for r in rewards for g in r.hit_set)
    n_gold = max((r.n_gold for r in rewards), default=0)
    if not n_gold:
        return [0.0] * len(rewards)
    return [sum(1.0 / counts[g] for g in r.hit_set) / n_gold for r in rewards]


def prompt_inputs(processor, image_path: Path, device):
    with Image.open(image_path) as source:
        inputs = processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "image", "image": source.convert("RGB")},
                                          {"type": "text", "text": FULLTEXT_PROMPT}]}],
            tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
        ).to(device)
    if "pixel_values" in inputs and "Qwen" not in type(processor).__name__:  # Qwen casts internally
        inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
    return inputs


def completion_logprobs(model, inputs, completion: torch.Tensor) -> torch.Tensor:
    """Per-token log-probabilities of `completion` (1-D) after the prompt in `inputs`."""
    prompt_length = inputs["input_ids"].shape[1]
    typed = [k for k in ("mm_token_type_ids", "token_type_ids") if k in inputs]
    full = {k: v for k, v in inputs.items() if k not in ("input_ids", "attention_mask", *typed)}
    full["input_ids"] = torch.cat([inputs["input_ids"], completion[None]], dim=1)
    full["attention_mask"] = torch.ones_like(full["input_ids"])
    for key in typed:
        full[key] = torch.cat([inputs[key], torch.zeros_like(completion[None])], dim=1)
    logits = model(**full, use_cache=False).logits[0, prompt_length - 1:-1].float()
    return torch.log_softmax(logits, dim=-1).gather(1, completion[:, None]).squeeze(1)


def prepare_model(args: argparse.Namespace):
    from peft import LoraConfig, PeftModel, get_peft_model

    merged_dir = args.merged_dir or args.output_dir / "sft_merged"
    model_class = Qwen3VLForConditionalGeneration if "qwen" in args.model.lower() else AutoModelForImageTextToText
    processor = AutoProcessor.from_pretrained(str(args.sft_adapter))
    if not (merged_dir / "config.json").exists():
        base = model_class.from_pretrained(args.model, dtype=torch.bfloat16)
        merged = PeftModel.from_pretrained(base, str(args.sft_adapter)).merge_and_unload(safe_merge=True)
        merged.save_pretrained(str(merged_dir))
        processor.save_pretrained(str(merged_dir))
        del base, merged
        print(f"Saved merged SFT model to {merged_dir}", flush=True)
    model = model_class.from_pretrained(
        str(merged_dir), dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
    if args.init_rl_adapter is not None:
        model = PeftModel.from_pretrained(model, str(args.init_rl_adapter), is_trainable=True)
        print(f"Continuing from RL adapter {args.init_rl_adapter}", flush=True)
    else:
        targets = LANGUAGE_TARGETS
        if args.vision_lora_blocks:
            depth = len(model.model.visual.blocks)
            vision = "|".join(str(i) for i in range(depth - args.vision_lora_blocks, depth))
            targets = (f"({LANGUAGE_TARGETS})|(model\\.visual\\.blocks\\.({vision})\\."
                       r"(attn\.(qkv|proj)|mlp\.(linear_fc1|linear_fc2)))")
        model = get_peft_model(model, LoraConfig(
            r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0, bias="none",
            target_modules=targets, task_type="CAUSAL_LM"))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.print_trainable_parameters()
    return model, processor


def main() -> int:
    args = parse_args()
    load_dotenv(args.env_file)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import wandb

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train = load_real_split(args.annotations, args.split_file, "train", args.limit_train)
    dev = load_real_split(args.annotations, args.split_file, "dev", args.limit_dev)
    lexicon = load_lexicon(args.lexicon)
    from rl_reward import set_name_match

    set_name_match(args.name_match)
    scorer = None
    if args.set_reward_weight:
        from set_reward import SetScorer

        scorer = SetScorer(args.set_model)
    model, processor = prepare_model(args)
    eos_ids = set(model.generation_config.eos_token_id if isinstance(model.generation_config.eos_token_id, list)
                  else [model.generation_config.eos_token_id])
    pad_id = processor.tokenizer.pad_token_id
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=args.learning_rate, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min(1.0, (step + 1) / max(1, args.warmup_steps)))
    for attempt in range(5):  # never let a busy W&B service kill an RL run
        try:
            wandb.init(project=args.wandb_project, name=args.wandb_run_name, config=vars(args) | {"train": len(train)})
            break
        except Exception as error:
            print(f"wandb init failed (attempt {attempt + 1}/5): {error}", flush=True)
            time.sleep(30)
    else:
        os.environ["WANDB_MODE"] = "offline"
        wandb.init(project=args.wandb_project, name=args.wandb_run_name, config=vars(args) | {"train": len(train)})
    summary_path = args.output_dir / "dev_eval" / "summary.json"

    def evaluate(seen: int) -> None:
        metrics = {"images_seen": seen}
        metrics.update(run_dev_pipeline(model, processor, dev, args.output_dir / "dev_eval", f"seen_{seen}",
                                        args.snap_threshold, args.annotations, args.split_file,
                                        args.max_new_tokens, args.lexicon, args.name_match))
        model.save_pretrained(str(args.output_dir / "dev_eval" / f"seen_{seen}_adapter"))
        summary = json.loads(summary_path.read_text()) if summary_path.exists() else []
        summary.append(metrics)
        summary_path.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
        print(f"[dev pipeline] images_seen {seen}: raw F1={metrics['dev_raw/name_f1']:.4f} "
              f"post-search F1={metrics['dev_pp/name_f1']:.4f}", flush=True)
        wandb.log({k: v for k, v in metrics.items() if k != "images_seen"}, step=seen)

    if not args.skip_initial_eval:
        evaluate(args.start_seen)
    seen, step_stats = args.start_seen, []
    start_epoch = args.start_seen // len(train)
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(args.epochs):
        order = list(range(len(train)))
        random.Random(args.seed + start_epoch + epoch).shuffle(order)
        for position, index in enumerate(order, 1):
            record = train[index]
            started = time.time()
            inputs = prompt_inputs(processor, record["image"], model.device)
            prompt_length = inputs["input_ids"].shape[1]
            model.eval()
            with torch.inference_mode():
                generated = model.generate(
                    **inputs, do_sample=True, temperature=args.temperature, top_p=1.0, top_k=0,
                    num_return_sequences=args.group, max_new_tokens=args.max_new_tokens, use_cache=True)
            model.train()
            completions = []
            for row in generated[:, prompt_length:]:
                tokens = row.tolist()
                end = next((i + 1 for i, t in enumerate(tokens) if t in eos_ids), len(tokens))
                completions.append(row[:end].clone())
            texts = [processor.tokenizer.decode(c, skip_special_tokens=True).strip() for c in completions]
            rewards = [image_reward(t, record["gold_medications"], lexicon, args.snap_threshold,
                                    args.reward_wrong_drug_penalty, args.reward_miss_penalty,
                                    raw_only=args.reward_mode == "raw") for t in texts]
            values = torch.tensor([r.total for r in rewards])
            if scorer is not None:
                marginal = scorer.credit(texts, record["gold_medications"], args.set_credit)
                values = values + args.set_reward_weight * torch.tensor(marginal, dtype=values.dtype)
            if args.diversity_bonus:
                values = values + args.diversity_bonus * torch.tensor(rarity_bonus(rewards))
            spread = float(values.std(unbiased=False))
            stats = {"reward/mean": float(values.mean()), "reward/max": float(values.max()),
                     "reward/group_std": spread,
                     "completion/tokens": statistics.mean(len(c) for c in completions),
                     "completion/truncated": sum(len(c) == args.max_new_tokens and int(c[-1]) not in eos_ids
                                                 for c in completions) / len(completions)}
            for key in rewards[0].components():
                stats[key] = statistics.mean(r.components()[key] for r in rewards)
            if spread > 1e-6:
                advantages = (values - values.mean()) / (spread + 1e-4)
                group_tokens = sum(len(c) for c in completions)
                kl_total = 0.0
                for completion, advantage in zip(completions, advantages.tolist()):
                    if len(completion) == 0 or int(completion[0]) == pad_id:
                        continue
                    logp = completion_logprobs(model, inputs, completion)
                    with torch.no_grad(), model.disable_adapter():
                        ref_logp = completion_logprobs(model, inputs, completion)
                    delta = ref_logp - logp
                    kl = torch.exp(delta) - delta - 1
                    per_token = -advantage * torch.exp(logp - logp.detach()) + args.beta * kl
                    (per_token.sum() / group_tokens / args.images_per_step).backward()
                    kl_total += float(kl.detach().sum())
                stats["kl"] = kl_total / group_tokens
            else:
                stats["kl"] = float("nan")
            stats["seconds"] = time.time() - started
            step_stats.append(stats)
            seen += 1

            if seen % args.images_per_step == 0:
                stats_mean = {k: statistics.mean(s[k] for s in step_stats if not math.isnan(s[k]))
                              for k in step_stats[0] if any(not math.isnan(s[k]) for s in step_stats)}
                stats_mean["grad_norm"] = float(torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], args.max_grad_norm))
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                stats_mean["lr"] = scheduler.get_last_lr()[0]
                stats_mean["epoch"] = epoch + position / len(order)
                wandb.log(stats_mean, step=seen)
                print(json.dumps({"seen": seen, **{k: float(f"{v:.4g}") for k, v in stats_mean.items()}}), flush=True)
                step_stats = []
            if seen % args.eval_every == 0:
                evaluate(seen)
    if seen % args.eval_every != 0:
        evaluate(seen)
    model.save_pretrained(str(args.output_dir / "final_adapter"))
    processor.save_pretrained(str(args.output_dir / "final_adapter"))
    wandb.finish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
