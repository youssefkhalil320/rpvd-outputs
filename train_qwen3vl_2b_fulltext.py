#!/usr/bin/env python3
"""LoRA fine-tune Qwen3-VL-2B to transcribe prescription full-text lines."""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import time
import random
import sys
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import Dataset
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    Qwen3VLForConditionalGeneration,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)
from transformers.trainer_utils import get_last_checkpoint


DEFAULT_MODEL = "Qwen/Qwen3-VL-2B-Instruct"
DEFAULT_DATASET = os.environ.get("SYNTHPRES_DATASET", "SynthPresV1")  # synthetic pages; not used by the final readers
FULLTEXT_PROMPT = """Read the handwritten prescription and transcribe every medication line exactly as written.
Include the medicine or product name, strength or dose, quantity, and dosage form when present.
Do not include usage instructions, frequency, doctor details, or printed template text.
Preserve the top-to-bottom order and return valid JSON only in this exact schema:
{"full_text":["first medication line","second medication line"]}
If no medication line is readable, return {"full_text":[]}."""
LINE_PROMPT = """Transcribe the single handwritten medication line exactly as written.
Include the medicine or product name, strength or dose, quantity, and dosage form when present.
Do not add explanations or infer missing text. Return valid JSON only in this exact schema:
{"full_text":["medication line"]}
If the line is unreadable, return {"full_text":[]}."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--data-dir", type=Path, default=Path("data/SynthPresV1"))
    parser.add_argument(
        "--skip-download", action="store_true",
        help="use the existing local train/validation splits without contacting the Hub",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/qwen3vl_2b_fulltext_lora"))
    parser.add_argument(
        "--training-mode", choices=("page", "line"), default="page",
        help="Train on complete pages or on medication-line crops derived from target bounding boxes.",
    )
    parser.add_argument(
        "--initial-adapter", type=Path,
        help="Continue training from an existing Qwen PEFT adapter.",
    )
    parser.add_argument(
        "--max-per-drug", type=int, default=0,
        help="For line mode, cap examples per drug_id to balance medicine identities (0 = no cap).",
    )
    parser.add_argument(
        "--max-validation-per-drug", type=int, default=0,
        help="Separate per-drug cap for line-mode validation (0 = use --max-per-drug).",
    )
    parser.add_argument(
        "--line-padding", type=float, default=0.12,
        help="Fractional padding around target bounding boxes in line mode.",
    )
    parser.add_argument(
        "--augment-lines", action="store_true",
        help="Apply synthetic camera/scan perturbations to training line crops.",
    )
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--wandb-project", default="prescriptions-qwen3vl-fulltext")
    parser.add_argument("--wandb-run-name", default="qwen3vl-2b-fulltext-lora")
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=8)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--max-pixels", type=int, default=2048 * 28 * 28)
    parser.add_argument("--min-pixels", type=int, default=256 * 28 * 28)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--limit-train", type=int, default=0)
    parser.add_argument("--limit-validation", type=int, default=0)
    parser.add_argument(
        "--resume", choices=("auto", "never"), default="auto",
        help="Resume the most recent checkpoint in output-dir when present.",
    )
    parser.add_argument(
        "--real-split-file", type=Path,
        help="Train on real normalized-gold images: 'train' split for training, 'dev' for "
             "validation and the per-epoch pipeline evaluation (make_real_split_v2.py output).",
    )
    parser.add_argument(
        "--real-annotations", type=Path,
        default=Path("normalized_gold_v1/merged_normalized_gold_annotations.json"),
    )
    parser.add_argument(
        "--real-snap-threshold", type=float, default=0.5,
        help="Lexicon snap threshold of the dev pipeline evaluation (chosen on dev).",
    )
    parser.add_argument("--eval-max-new-tokens", type=int, default=256)
    parser.add_argument("--real-lexicon", type=Path, default=Path("egy_drugs_db.txt"),
                        help="Drug lexicon for the dev pipeline's lexicon snapping.")
    parser.add_argument("--real-name-match", choices=("strict", "canonical"), default="strict")
    parser.add_argument("--merge-initial-adapter", action="store_true",
                        help="Merge --initial-adapter into the base weights and train a fresh LoRA on top.")
    parser.add_argument("--vision-lora-blocks", type=int, default=0,
                        help="Also put LoRA on the last N vision-encoder blocks (attn qkv/proj, mlp fc1/fc2).")
    parser.add_argument("--augment-real", action="store_true",
                        help="Online photometric/geometric augmentation of real training pages.")
    parser.add_argument("--extra-train-jsonl", type=Path,
                        help="Extra training pages (JSONL {key, image, full_text}), e.g. gold-style synthetic or pseudo-labels.")
    parser.add_argument("--extra-train-limit", type=int, default=0, help="Random subset size of --extra-train-jsonl (0 = all)")
    parser.add_argument("--no-real-train", action="store_true",
                        help="Train only on --extra-train-jsonl (real dev is still used for evaluation).")
    parser.add_argument("--real-targets-jsonl", type=Path,
                        help="Override real training targets: JSONL rows {key, full_text} (e.g. best-of-N samples).")
    return parser.parse_args()


def load_dotenv(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Environment file not found: {path}")
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'\"")
        if key and key not in os.environ:
            os.environ[key] = value


def download_training_splits(repo_id: str, data_dir: Path) -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=data_dir,
        allow_patterns=[
            "samples/train/*.jpg", "samples/train/*.json",
            "samples/validation/*.jpg", "samples/validation/*.json",
        ],
    )


def load_split(data_dir: Path, split: str, limit: int = 0) -> list[dict[str, Any]]:
    split_dir = data_dir / "samples" / split
    annotations = sorted(split_dir.glob("*.json"))
    if limit > 0:
        annotations = annotations[:limit]
    records = []
    for annotation_path in annotations:
        annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
        image_path = annotation_path.with_suffix(".jpg")
        medicines = annotation.get("medicines")
        if not image_path.is_file():
            raise FileNotFoundError(f"Missing image for {annotation_path}: {image_path}")
        if not isinstance(medicines, list) or not medicines or not all(
            isinstance(value, str) and value.strip() for value in medicines
        ):
            raise ValueError(f"Invalid medicines list in {annotation_path}")
        records.append({
            "key": annotation.get("key", annotation_path.stem),
            "image": image_path,
            "full_text": medicines,
        })
    if not records:
        raise RuntimeError(f"No {split} records found under {split_dir}")
    return records


def load_line_split(
    data_dir: Path,
    split: str,
    max_per_drug: int = 0,
    limit: int = 0,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Load target bounding boxes and balance them by canonical drug identity."""
    split_dir = data_dir / "samples" / split
    grouped: dict[str, list[dict[str, Any]]] = {}
    for annotation_path in sorted(split_dir.glob("*.json")):
        annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
        image_path = annotation_path.with_suffix(".jpg")
        if not image_path.is_file():
            raise FileNotFoundError(f"Missing image for {annotation_path}: {image_path}")
        for target_index, target in enumerate(annotation.get("targets", [])):
            if not isinstance(target, dict):
                continue
            text = target.get("text")
            bbox = target.get("bbox")
            drug_id = str(target.get("drug_id") or "").strip()
            if not isinstance(text, str) or not text.strip():
                continue
            if not (
                isinstance(bbox, list) and len(bbox) == 4
                and all(isinstance(value, (int, float)) for value in bbox)
            ):
                raise ValueError(f"Invalid target bbox in {annotation_path}: {bbox!r}")
            identity = drug_id or text.strip().upper()
            grouped.setdefault(identity, []).append({
                "key": f"{annotation_path.stem}_line_{target_index}",
                "image": image_path,
                "bbox": [float(value) for value in bbox],
                "drug_id": identity,
                "full_text": [text.strip()],
            })
    rng = random.Random(seed)
    records: list[dict[str, Any]] = []
    for identity in sorted(grouped):
        examples = grouped[identity]
        rng.shuffle(examples)
        records.extend(examples[:max_per_drug] if max_per_drug > 0 else examples)
    rng.shuffle(records)
    if limit > 0:
        records = records[:limit]
    if not records:
        raise RuntimeError(f"No {split} line records found under {split_dir}")
    return records


def real_target_line(medication: dict[str, Any]) -> str:
    """Gold medication -> one transcription line: NAME [DOSE] [FORM], upper-cased like SynthPres."""
    parts = []
    for field in ("medication_name", "dose", "dosage_form"):
        value = str(medication.get(field) or "").strip()
        if value and value.lower() not in {"missing", "none", "null", "n/a"}:
            parts.append(value)
    return " ".join(parts).upper()


def load_real_split(annotations: Path, split_file: Path, split: str, limit: int = 0) -> list[dict[str, Any]]:
    from predict_normalized_gold_gemma3 import load_records

    keys = set(json.loads(split_file.read_text(encoding="utf-8"))[split])
    records = []
    for record in load_records(annotations.resolve()):
        if record["key"] not in keys:
            continue
        medications = [m for m in record["annotation"].get("medications") or []
                       if isinstance(m, dict) and str(m.get("medication_name") or "").strip()]
        records.append({
            "key": record["key"],
            "image": record["image"],
            "image_filename": record["annotation"].get("image_filename"),
            "gold_medications": record["annotation"].get("medications", []),
            "full_text": [real_target_line(m) for m in medications],
        })
    if len(records) != len(keys):
        raise RuntimeError(f"Found {len(records)} of {len(keys)} {split} images in {annotations}")
    return records[:limit] if limit > 0 else records


def run_dev_pipeline(model, processor, records, out: Path, tag: str, snap_threshold: float,
                     annotations: Path, split_file: Path, max_new_tokens: int = 256,
                     lexicon: Path = Path("egy_drugs_db.txt"), name_match: str = "strict") -> dict[str, float]:
    """Greedy-decode dev, run postprocess + snap, score raw and post-search with the real evaluator.

    Writes {out}/{tag}_{raw,pp}.jsonl and their evaluator outputs; returns dev_raw/* and dev_pp/*.
    """
    import subprocess

    from qwen3vl_extract_synthpres import extract_fulltext_object

    out.mkdir(parents=True, exist_ok=True)
    raw_path = out / f"{tag}_raw.jsonl"
    was_training = model.training
    model.eval()
    with raw_path.open("w", encoding="utf-8") as output:
        for record in records:
            row = {"key": record["key"], "image_filename": record["image_filename"],
                   "image": str(record["image"]), "full_text": [],
                   "gold_medications": record["gold_medications"], "raw_response": "", "error": ""}
            with Image.open(record["image"]) as source:
                image = source.convert("RGB")
                inputs = processor.apply_chat_template(
                    [{"role": "user", "content": [{"type": "image", "image": image},
                                                  {"type": "text", "text": FULLTEXT_PROMPT}]}],
                    tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
                ).to(model.device)
            if "pixel_values" in inputs and "Qwen" not in type(processor).__name__:  # Qwen casts internally
                inputs["pixel_values"] = inputs["pixel_values"].to(model.dtype)
            with torch.inference_mode():
                generated = model.generate(**inputs, max_new_tokens=max_new_tokens,
                                           do_sample=False, use_cache=True)
            raw = processor.batch_decode(
                generated[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True,
                clean_up_tokenization_spaces=False)[0].strip()
            row["raw_response"] = raw
            try:
                row["full_text"] = [m["full_text"] for m in extract_fulltext_object(raw)["medicines"]]
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    if was_training:
        model.train()

    pp_path = out / f"{tag}_pp.jsonl"
    subprocess.run([sys.executable, "postprocess_predictions.py", "--input", str(raw_path),
                    "--output", str(pp_path), "--snap-threshold", str(snap_threshold),
                    "--lexicon", str(lexicon)],
                   check=True, stdout=subprocess.DEVNULL)
    metrics: dict[str, float] = {}
    for kind, path in (("raw", raw_path), ("pp", pp_path)):
        outdir = out / f"{tag}_{kind}_eval"
        subprocess.run([sys.executable, "evaluate_real_fields_from_fulltext.py", "--input", str(path),
                        "--outdir", str(outdir), "--annotations", str(annotations),
                        "--synth-data-dir", "data/SynthPresMerged",
                        "--split-file", str(split_file), "--split", "dev", "--name-match", name_match,
                        "--bootstrap", "1"], check=True, stdout=subprocess.DEVNULL)
        overall = json.loads((outdir / "results.json").read_text(encoding="utf-8"))["overall"]
        for name in ("name_f1", "name_recall", "name_precision", "name_tolerant_f1",
                     "name_corpus_cer", "schema_validity", "insertions", "omissions"):
            metrics[f"dev_{kind}/{name}"] = overall[name]
    return metrics


class RealDevPipelineCallback(TrainerCallback):
    """After every epoch: run_dev_pipeline on dev, save the epoch adapter, log to Weights & Biases.

    Writes dev_eval/epoch_N_{raw,pp}.jsonl, their evaluator outputs, the epoch adapter, and
    dev_eval/summary.json.
    """

    def __init__(self, records, processor, args: argparse.Namespace):
        self.records = records
        self.processor = processor
        self.args = args
        self.out = args.output_dir / "dev_eval"
        self.summary_path = self.out / "summary.json"

    def on_epoch_end(self, train_args, state, control, model=None, **kwargs):
        import wandb

        epoch = round(state.epoch or 0)
        metrics: dict[str, float] = {"epoch": epoch}
        metrics.update(run_dev_pipeline(
            model, self.processor, self.records, self.out, f"epoch_{epoch}", self.args.real_snap_threshold,
            self.args.real_annotations, self.args.real_split_file, self.args.eval_max_new_tokens,
            self.args.real_lexicon, self.args.real_name_match))
        model.save_pretrained(str(self.out / f"epoch_{epoch}_adapter"))
        summary = json.loads(self.summary_path.read_text()) if self.summary_path.exists() else []
        summary.append(metrics)
        self.summary_path.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
        print(f"[dev pipeline] epoch {epoch}: raw F1={metrics['dev_raw/name_f1']:.4f} "
              f"post-search F1={metrics['dev_pp/name_f1']:.4f}", flush=True)
        if wandb.run is not None:
            wandb.log({k: v for k, v in metrics.items() if k != "epoch"}, step=state.global_step)
        return control


def common_prefix_length(left: torch.Tensor, right: torch.Tensor) -> int:
    limit = min(left.numel(), right.numel())
    unequal = torch.nonzero(left[:limit] != right[:limit], as_tuple=False)
    return int(unequal[0].item()) if unequal.numel() else limit


class PrescriptionFullTextDataset(Dataset):
    def __init__(
        self,
        records: list[dict[str, Any]],
        processor: Any,
        prompt: str = FULLTEXT_PROMPT,
        line_padding: float = 0.12,
        augment: bool = False,
    ):
        self.records = records
        self.processor = processor
        self.prompt = prompt
        self.line_padding = line_padding
        self.augment = augment

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        record = self.records[index]
        target = json.dumps(
            {"full_text": record["full_text"]},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        with Image.open(record["image"]) as source:
            image = source.convert("RGB")
            if "bbox" in record:
                x1, y1, x2, y2 = record["bbox"]
                width, height = x2 - x1, y2 - y1
                pad_x = width * self.line_padding
                pad_y = height * self.line_padding
                crop_box = (
                    max(0, math.floor(x1 - pad_x)),
                    max(0, math.floor(y1 - pad_y)),
                    min(image.width, math.ceil(x2 + pad_x)),
                    min(image.height, math.ceil(y2 + pad_y)),
                )
                image = image.crop(crop_box)
                if self.augment:
                    image = augment_line_crop(image)
            elif self.augment:
                image = augment_real_page(image)
            user = {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": self.prompt},
                ],
            }
            prompt_inputs = self.processor.apply_chat_template(
                [user], tokenize=True, add_generation_prompt=True,
                return_dict=True, return_tensors="pt",
            )
            full_inputs = self.processor.apply_chat_template(
                [user, {"role": "assistant", "content": target}],
                tokenize=True, add_generation_prompt=False,
                return_dict=True, return_tensors="pt",
            )

        prompt_length = common_prefix_length(
            prompt_inputs["input_ids"][0], full_inputs["input_ids"][0]
        )
        labels = full_inputs["input_ids"].clone()
        labels[:, :prompt_length] = -100
        labels[full_inputs["attention_mask"] == 0] = -100
        if not torch.any(labels != -100):
            raise RuntimeError(f"No supervised assistant tokens for {record['key']}")
        full_inputs["labels"] = labels
        return dict(full_inputs)


def augment_real_page(image: Image.Image) -> Image.Image:
    """Online augmentation for real prescription photos: small rotation, lighting, colour, blur,
    resolution loss and JPEG compression. No occluders, so every labelled line stays visible."""
    if random.random() < 0.7:
        image = image.rotate(random.uniform(-5, 5), resample=Image.Resampling.BICUBIC, expand=True,
                             fillcolor=tuple(int(v) for v in image.resize((1, 1)).getpixel((0, 0))))
    image = ImageEnhance.Brightness(image).enhance(random.uniform(0.75, 1.2))
    image = ImageEnhance.Contrast(image).enhance(random.uniform(0.7, 1.3))
    image = ImageEnhance.Color(image).enhance(random.uniform(0.6, 1.3))
    if random.random() < 0.3:
        image = image.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 1.2)))
    if random.random() < 0.4:
        scale = random.uniform(0.5, 0.85)
        reduced = image.resize((max(64, round(image.width * scale)), max(64, round(image.height * scale))),
                               Image.Resampling.BILINEAR)
        image = reduced.resize(image.size, Image.Resampling.BILINEAR)
    if random.random() < 0.5:
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=random.randint(35, 85))
        buffer.seek(0)
        with Image.open(buffer) as compressed:
            image = compressed.convert("RGB")
    return image


def augment_line_crop(image: Image.Image) -> Image.Image:
    """Lightweight online domain randomization using PIL only."""
    image = image.rotate(
        random.uniform(-2.5, 2.5),
        resample=Image.Resampling.BICUBIC,
        expand=False,
        fillcolor=(245, 245, 240),
    )
    image = ImageEnhance.Brightness(image).enhance(random.uniform(0.72, 1.18))
    image = ImageEnhance.Contrast(image).enhance(random.uniform(0.65, 1.35))
    if random.random() < 0.35:
        image = image.filter(ImageFilter.GaussianBlur(random.uniform(0.2, 1.1)))
    if random.random() < 0.45:
        scale = random.uniform(0.55, 0.9)
        reduced = image.resize(
            (max(32, round(image.width * scale)), max(16, round(image.height * scale))),
            Image.Resampling.BILINEAR,
        )
        image = reduced.resize(image.size, Image.Resampling.BILINEAR)
    if random.random() < 0.45:
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=random.randint(35, 82))
        buffer.seek(0)
        with Image.open(buffer) as compressed:
            image = compressed.convert("RGB")
    return image


class SingleExampleCollator:
    """Images have variable token grids; the initial recipe uses batch size one."""

    def __call__(self, features: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        if len(features) != 1:
            raise ValueError("This collator requires --batch-size 1")
        return features[0]


def main() -> int:
    args = parse_args()
    if args.batch_size != 1:
        raise ValueError("Use --batch-size 1; increase effective batch via gradient accumulation")
    load_dotenv(args.env_file)
    if not os.environ.get("WANDB_API_KEY"):
        raise RuntimeError("WANDB_API_KEY is not set in the environment or .env")
    os.environ["WANDB_PROJECT"] = args.wandb_project
    os.environ["WANDB_NAME"] = args.wandb_run_name
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    import wandb
    from peft import LoraConfig, get_peft_model

    for attempt in range(5):  # the W&B service is sometimes busy; never let logging kill a training job
        try:
            wandb.login(key=os.environ["WANDB_API_KEY"], relogin=True)
            break
        except Exception as error:
            print(f"wandb login failed (attempt {attempt + 1}/5): {error}", flush=True)
            time.sleep(30)
    else:
        os.environ["WANDB_MODE"] = "offline"
        print("wandb unavailable: logging offline", flush=True)
    if not args.skip_download and args.real_split_file is None:
        download_training_splits(args.dataset, args.data_dir)
    if args.real_split_file is not None:
        if args.training_mode != "page":
            raise ValueError("--real-split-file supports --training-mode page only")
        train_records = load_real_split(args.real_annotations, args.real_split_file, "train", args.limit_train)
        validation_records = load_real_split(
            args.real_annotations, args.real_split_file, "dev", args.limit_validation)
        if args.real_targets_jsonl:
            override = {}
            for line in args.real_targets_jsonl.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    override[row["key"]] = row["full_text"]
            train_records = [{**r, "full_text": override[r["key"]]} for r in train_records if r["key"] in override]
            print(f"training targets overridden from {args.real_targets_jsonl}: {len(train_records)} images")
        if args.no_real_train:
            train_records = []
        if args.extra_train_jsonl:
            extra = [json.loads(line) for line in args.extra_train_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
            random.Random(args.seed).shuffle(extra)
            if args.extra_train_limit:
                extra = extra[:args.extra_train_limit]
            train_records = train_records + [{"key": r["key"], "image": Path(r["image"]), "full_text": r["full_text"]}
                                             for r in extra]
            random.Random(args.seed).shuffle(train_records)
            print(f"added {len(extra)} extra training pages from {args.extra_train_jsonl}; train={len(train_records)}")
    elif args.training_mode == "line":
        train_records = load_line_split(
            args.data_dir, "train", args.max_per_drug, args.limit_train, args.seed
        )
        validation_records = load_line_split(
            args.data_dir,
            "validation",
            args.max_validation_per_drug or args.max_per_drug,
            args.limit_validation,
            args.seed,
        )
    else:
        train_records = load_split(args.data_dir, "train", args.limit_train)
        validation_records = load_split(args.data_dir, "validation", args.limit_validation)
    print(f"train={len(train_records)} validation={len(validation_records)}")

    is_qwen = "qwen" in args.model.lower()
    # pixel limits are Qwen's; other families (Gemma-3 for the second-family check) keep their own preprocessing
    pixel_args = {"min_pixels": args.min_pixels, "max_pixels": args.max_pixels} if is_qwen else {}
    processor = AutoProcessor.from_pretrained(args.model, **pixel_args)
    model = (Qwen3VLForConditionalGeneration if is_qwen else AutoModelForImageTextToText).from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    )
    model.config.use_cache = False
    (model.model.visual if is_qwen else model.model.vision_tower).requires_grad_(False)

    language_targets = (
        r"model\.language_model\.layers\.\d+\."
        r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|"
        r"mlp\.(gate_proj|up_proj|down_proj))"
    )
    if args.vision_lora_blocks:
        depth = len(model.model.visual.blocks)
        first = depth - args.vision_lora_blocks
        vision = "|".join(str(i) for i in range(first, depth))
        language_targets = (
            f"({language_targets})|(model\\.visual\\.blocks\\.({vision})\\."
            r"(attn\.(qkv|proj)|mlp\.(linear_fc1|linear_fc2)))"
        )
    if args.initial_adapter is not None and args.merge_initial_adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(args.initial_adapter)).merge_and_unload()
        print(f"Merged {args.initial_adapter} into the base weights; training a fresh LoRA")
    if args.initial_adapter is not None and not args.merge_initial_adapter:
        from peft import PeftModel

        if not args.initial_adapter.is_dir():
            raise FileNotFoundError(f"Initial adapter not found: {args.initial_adapter}")
        model = PeftModel.from_pretrained(
            model, str(args.initial_adapter), is_trainable=True
        )
        print(f"Continuing from adapter {args.initial_adapter}")
    else:
        lora_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            target_modules=language_targets,
            modules_to_save=["merger" if is_qwen else "multi_modal_projector"],
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    prompt = LINE_PROMPT if args.training_mode == "line" else FULLTEXT_PROMPT
    train_dataset = PrescriptionFullTextDataset(
        train_records,
        processor,
        prompt=prompt,
        line_padding=args.line_padding,
        augment=(args.training_mode == "line" and args.augment_lines)
        or (args.real_split_file is not None and args.augment_real),
    )
    validation_dataset = PrescriptionFullTextDataset(
        validation_records,
        processor,
        prompt=prompt,
        line_padding=args.line_padding,
        augment=False,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    updates_per_epoch = math.ceil(
        len(train_dataset) / (args.batch_size * args.gradient_accumulation)
    )
    total_update_steps = math.ceil(updates_per_epoch * args.epochs)
    warmup_steps = max(1, round(total_update_steps * 0.03))
    print(
        f"optimizer updates={total_update_steps} warmup_steps={warmup_steps} "
        f"effective_batch={args.batch_size * args.gradient_accumulation}"
    )
    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        run_name=args.wandb_run_name,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.gradient_accumulation,
        learning_rate=args.learning_rate,
        warmup_steps=warmup_steps,
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        optim="adamw_torch",
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=args.logging_steps,
        save_total_limit=3,
        # Real-data runs pick the checkpoint by dev pipeline F1 (dev_eval/summary.json), not loss.
        load_best_model_at_end=args.real_split_file is None,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to=["wandb"],
        remove_unused_columns=False,
        dataloader_num_workers=args.num_workers,
        dataloader_pin_memory=True,
        seed=args.seed,
        data_seed=args.seed,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=SingleExampleCollator(),
        callbacks=[RealDevPipelineCallback(validation_records, processor, args)]
        if args.real_split_file is not None else None,
    )
    checkpoint = None
    if args.resume == "auto":
        checkpoint = get_last_checkpoint(str(args.output_dir))
        if checkpoint:
            print(f"Resuming from {checkpoint}")
    train_result = trainer.train(resume_from_checkpoint=checkpoint)
    trainer.save_state()
    final_dir = args.output_dir / "final_adapter"
    trainer.save_model(str(final_dir))
    processor.save_pretrained(final_dir)
    trainer.log_metrics("train", train_result.metrics)
    trainer.save_metrics("train", train_result.metrics)
    eval_metrics = trainer.evaluate()
    trainer.log_metrics("eval", eval_metrics)
    trainer.save_metrics("eval", eval_metrics)
    wandb.finish()
    print(f"Saved final adapter and processor to {final_dir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        raise SystemExit(130)
