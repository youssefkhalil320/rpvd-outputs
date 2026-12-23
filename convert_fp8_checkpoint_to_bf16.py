#!/usr/bin/env python3
"""Convert a per-tensor FP8 (e4m3) Hugging Face checkpoint to plain bf16 for GPUs without FP8 kernels.

Every FP8 tensor X is replaced by bf16(X * S), where S is its companion scale: `<name>_scale_inv`
for fused tensors (e.g. mlp.experts.gate_up_proj, scale shape [experts, 1, 1]) or
`<prefix>.weight_scale_inv` for linear weights (scalar). Scale and activation-scale tensors are
dropped and quantization_config is removed from config.json. Other files are copied unchanged.
Output shards are capped at --shard-gib.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def scale_name(name: str, names: set[str]) -> str | None:
    for candidate in (f"{name}_scale_inv", name[: -len("weight")] + "weight_scale_inv" if name.endswith("weight") else ""):
        if candidate and candidate in names:
            return candidate
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard-gib", type=float, default=10.0)
    args = parser.parse_args()
    index = json.loads((args.source / "model.safetensors.index.json").read_text())["weight_map"]
    names = set(index)
    args.output.mkdir(parents=True, exist_ok=True)

    shard, shard_bytes, shard_id, weight_map = {}, 0, 0, {}

    def flush():
        nonlocal shard, shard_bytes, shard_id
        if shard:
            shard_id += 1
            filename = f"model-{shard_id:05d}.safetensors"
            save_file(shard, str(args.output / filename), metadata={"format": "pt"})
            weight_map.update({k: filename for k in shard})
            print(f"wrote {filename} ({shard_bytes / 2**30:.1f} GiB)", flush=True)
            shard, shard_bytes = {}, 0

    converted = 0
    for filename in sorted(set(index.values())):
        with safe_open(str(args.source / filename), "pt") as handle:
            for name in handle.keys():
                if name.endswith(("scale_inv", "activation_scale")):
                    continue
                tensor = handle.get_tensor(name)
                if tensor.dtype == torch.float8_e4m3fn:
                    scale = scale_name(name, names)
                    if scale is None:
                        raise KeyError(f"No scale for FP8 tensor {name}")
                    with safe_open(str(args.source / index[scale]), "pt") as scale_handle:
                        factor = scale_handle.get_tensor(scale).to(torch.float32)
                    tensor = (tensor.to(torch.float32) * factor).to(torch.bfloat16)
                    converted += 1
                shard[name] = tensor.contiguous()
                shard_bytes += tensor.numel() * tensor.element_size()
                if shard_bytes >= args.shard_gib * 2**30:
                    flush()
    flush()
    total = sum((args.output / f).stat().st_size for f in set(weight_map.values()))
    (args.output / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": total}, "weight_map": weight_map}, indent=1))

    config = json.loads((args.source / "config.json").read_text())
    config.pop("quantization_config", None)
    for sub in config.values():
        if isinstance(sub, dict):
            sub.pop("quantization_config", None)
    (args.output / "config.json").write_text(json.dumps(config, indent=2))
    for path in args.source.iterdir():
        if path.suffix != ".safetensors" and path.name not in (
                "config.json", "model.safetensors.index.json", "consolidated.safetensors.index.json"):
            shutil.copy(path, args.output / path.name)
    print(f"converted {converted} FP8 tensors; {len(weight_map)} tensors, {total / 2**30:.1f} GiB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
