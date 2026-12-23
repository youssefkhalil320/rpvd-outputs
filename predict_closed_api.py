#!/usr/bin/env python3
"""Zero-shot full-text prediction with closed models through OpenRouter (closed-model comparison).

Same prompt (FULLTEXT_PROMPT), same parser (extract_fulltext_object) and same output rows as
predict_zero_shot_vlm.py, so the files score with fair_compare.py unchanged. The image is sent as-is
(no re-encoding). Closed reasoning APIs give no greedy decoding, so provider-default sampling is used.
Extra fields per row: usage (tokens, reasoning tokens, cost in USD as billed by OpenRouter).
A hard budget stop (--max-usd) is checked before every request. Resumes by skipping keys already in --output.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from predict_normalized_gold_gemma3 import load_records
from qwen3vl_extract_synthpres import extract_fulltext_object
from train_qwen3vl_2b_fulltext import FULLTEXT_PROMPT

THINK_RE = re.compile(r"<think>.*?</think>", re.S)
URL = "https://openrouter.ai/api/v1/chat/completions"
MIME = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}


def api_key(env_file: Path) -> str:
    for line in env_file.read_text().splitlines():
        if line.startswith("OPENROUTER_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("OPENROUTER_API_KEY not in " + str(env_file))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, help="OpenRouter id, e.g. anthropic/claude-opus-5.5")
    p.add_argument("--annotations", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--effort", default="high", choices=["low", "medium", "high"])
    p.add_argument("--max-tokens", type=int, default=32000, help="thinking + answer")
    p.add_argument("--max-usd", type=float, required=True, help="stop once this file's billed cost reaches it")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--env-file", type=Path, default=Path(".env"))
    a = p.parse_args()

    key = api_key(a.env_file)
    records = load_records(a.annotations.resolve())
    if a.limit > 0:
        records = records[:a.limit]
    done, spent = set(), 0.0
    if a.output.exists():
        for line in a.output.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                spent += (r.get("usage") or {}).get("cost") or 0.0
                if not r["error"]:
                    done.add(r["key"])
    pending = [r for r in records if r["key"] not in done]
    print(f"{a.model}: images {len(records)} | done {len(done)} | pending {len(pending)} | spent ${spent:.3f}", flush=True)
    lock = threading.Lock()
    state = {"spent": spent, "stopped": False}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    out = a.output.open("a", encoding="utf-8")

    def one(record):
        with lock:
            if state["spent"] >= a.max_usd:
                state["stopped"] = True
                return
        ann = record["annotation"]
        row = {"key": record["key"], "image_filename": ann.get("image_filename"), "image": str(record["image"]),
               "full_text": [], "gold_medications": ann.get("medications", []), "raw_response": "", "error": "",
               "seconds": 0.0, "model": a.model, "effort": a.effort, "usage": None}
        img = base64.b64encode(record["image"].read_bytes()).decode()
        body = {"model": a.model, "max_tokens": a.max_tokens, "reasoning": {"effort": a.effort},
                "usage": {"include": True},
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": f"data:{MIME[record['image'].suffix.lower()]};base64,{img}"}},
                    {"type": "text", "text": FULLTEXT_PROMPT}]}]}
        t0 = time.time()
        for attempt in range(4):
            try:
                resp = requests.post(URL, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=600)
                d = resp.json()
                if resp.status_code != 200 or "choices" not in d:
                    raise RuntimeError(f"HTTP {resp.status_code}: {json.dumps(d)[:300]}")
                u = d.get("usage") or {}
                row["usage"] = {"prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
                                "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                                "cost": u.get("cost"), "provider": d.get("provider")}
                raw = (d["choices"][0]["message"].get("content") or "").strip()
                row["raw_response"] = raw
                row["finish_reason"] = d["choices"][0].get("finish_reason")
                row["error"] = ""
                row["full_text"] = [m["full_text"] for m in extract_fulltext_object(THINK_RE.sub("", raw).strip())["medicines"]]
                break
            except Exception as exc:  # parse failures keep the raw response and are not retried
                row["error"] = f"{type(exc).__name__}: {exc}"
                if row["raw_response"] or attempt == 3:
                    break
                time.sleep(5 * (attempt + 1))
        row["seconds"] = round(time.time() - t0, 2)
        with lock:
            state["spent"] += (row["usage"] or {}).get("cost") or 0.0
            out.write(json.dumps(row, ensure_ascii=False) + "\n"); out.flush()
            u = row["usage"] or {}
            print(f"{record['key'][:40]} | meds {len(row['full_text'])} | reason_tok {u.get('reasoning_tokens')} | "
                  f"${u.get('cost') or 0:.4f} | total ${state['spent']:.3f} {row['error'][:120]}", flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, pending))
    out.close()
    if state["stopped"]:
        print(f"BUDGET STOP at ${state['spent']:.3f}", file=sys.stderr)
    print(f"{a.model}: total billed ${state['spent']:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
