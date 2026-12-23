#!/usr/bin/env python3
"""OCR baselines for the prescription task. Each writes rows like predict_zero_shot_vlm.py:
{key, image_filename, gold_medications, full_text: [lines], raw_response, error, seconds}; fair_compare.py scores
them (--field lines for page OCR, where every printed and handwritten line is output, so lines that do not
match the drug list can be dropped; --field raw_response for the LLM-extracted files).

  vlm      OCR-specialised VLMs (page -> text), each with its documented OCR prompt, greedy, 1024 new tokens.
  trocr    microsoft/trocr-large-handwritten on line crops from a box file (oracle: gold-guided line boxes).
  easyocr  EasyOCR, English, page level.            paddleocr  PaddleOCR 3.7 default (PP-OCRv6), English, CPU, page level.
  extract  text LLM (Qwen3-8B, no thinking, greedy) picks the medication lines from an OCR file.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

OLMOCR_PROMPT = ("Attached is one page of a document that you must process. Just return the plain text representation of "
                 "this document as if you were reading it naturally. Convert equations to LateX and tables to HTML.\n"
                 "If there are any figures or charts, label them with the following markdown syntax ![Alt text describing "
                 "the contents of the figure](page_startx_starty_width_height.png)\nReturn your output as markdown, with a "
                 "front matter section on top specifying values for the primary_language, is_rotation_valid, "
                 "rotation_correction, is_table, and is_diagram parameters.")
NANONETS_PROMPT = ("Extract the text from the above document as if you were reading it naturally. Return the tables in html "
                   "format. Return the equations in LaTeX representation. If there is an image in the document and image "
                   "caption is not present, add a small description of the image inside the <img></img> tag; otherwise, add "
                   "the image caption inside <img></img>. Watermarks should be wrapped in brackets. Ex: "
                   "<watermark>OFFICIAL COPY</watermark>. Page numbers should be wrapped in brackets. Ex: "
                   "<page_number>14</page_number> or <page_number>9/22</page_number>. Prefer using ☐ and ☑ for check boxes.")
VLMS = {  # name: (model id, prompt or None for image only)
    "olmocr2": ("allenai/olmOCR-2-7B-1025", OLMOCR_PROMPT),
    "nanonets_ocr2": ("nanonets/Nanonets-OCR2-3B", NANONETS_PROMPT),
    "paddleocr_vl": ("PaddlePaddle/PaddleOCR-VL", "OCR:"),
    "glm_ocr": ("zai-org/GLM-OCR", "Text Recognition:"),
    "lighton_ocr2": ("lightonai/LightOnOCR-2-1B", None),
    "got_ocr2": ("stepfun-ai/GOT-OCR-2.0-hf", None),
}
EXTRACT_PROMPT = ("Below is OCR text from a handwritten medical prescription. Return the medication lines (medicine or "
                  "product name, strength or dose, quantity, and dosage form when present), one per prescribed item, in "
                  "top-to-bottom order, as JSON only: {\"full_text\": [\"first medication line\", ...]}. If none, return "
                  "{\"full_text\": []}.\n\nOCR text:\n")


def records(annotations: Path) -> list[dict]:
    rows = json.loads(annotations.read_text())
    return [{"key": Path(a["image_filename"]).stem, "image_filename": a["image_filename"],
             "image": Path(a.get("image_path") or f"images/{a['image_filename']}"),
             "gold_medications": a.get("medications", [])} for a in rows]


def text_lines(text: str) -> list[str]:
    """Page text -> lines: drop front matter, markdown/HTML/LaTeX markup and empty lines."""
    text = re.sub(r"^---.*?---\s*", "", text, flags=re.S)
    text = re.sub(r"<[^>]+>", "\n", text)
    text = re.sub(r"\\(?:text|mathrm|textbf)\{([^{}]*)\}", r"\1", text).replace("$", "")  # LightOnOCR: $\text{...}$
    out = []
    for line in text.splitlines():
        line = re.sub(r"^[#>*\-\s|]+|[|*]+$", "", line).replace("|", " ").strip()
        if line and not re.fullmatch(r"[\W_]+", line):
            out.append(line)
    return out


def run(rows: list[dict], output: Path, predict) -> None:
    done = {json.loads(l)["key"] for l in output.read_text().splitlines()} if output.exists() else set()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a", encoding="utf-8") as out:
        for r in rows:
            if r["key"] in done:
                continue
            row = {k: r[k] for k in ("key", "image_filename", "gold_medications")}
            start = time.time()
            try:
                raw, lines = predict(r)
                row.update(raw_response=raw, full_text=lines, error="")
            except Exception as exc:  # one bad page must not stop the run
                row.update(raw_response="", full_text=[], error=f"{type(exc).__name__}: {exc}"[:300])
                print(r["key"], row["error"], file=sys.stderr, flush=True)
            row["seconds"] = round(time.time() - start, 2)
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()


def vlm(args, rows):
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor, LightOnOcrForConditionalGeneration
    model_id, prompt = VLMS[args.system]
    processor = AutoProcessor.from_pretrained(model_id)
    # the Auto class leaves LightOnOCR's vision tower randomly initialised (key mismatch); its own class loads it
    cls = LightOnOcrForConditionalGeneration if args.system == "lighton_ocr2" else AutoModelForImageTextToText
    model, info = cls.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto", output_loading_info=True,
                                      attn_implementation="eager" if args.system == "got_ocr2" else "sdpa")
    if info["missing_keys"]:
        raise SystemExit(f"{model_id}: {len(info['missing_keys'])} weights missing, e.g. {sorted(info['missing_keys'])[:3]}")
    model.eval()

    def predict(r):
        with Image.open(r["image"]) as src:
            image = src.convert("RGB")
        if args.system == "got_ocr2":  # plain-OCR API of the HF port
            inputs = processor(image, return_tensors="pt").to(model.device)
            stop = {"stop_strings": "<|im_end|>", "tokenizer": processor.tokenizer}
        else:
            content = [{"type": "image", "image": image}] + ([{"type": "text", "text": prompt}] if prompt else [])
            inputs = processor.apply_chat_template([{"role": "user", "content": content}], tokenize=True,
                                                   add_generation_prompt=True, return_dict=True, return_tensors="pt").to(model.device)
            stop = {}
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(model.dtype)
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=1024, do_sample=False, **stop)
        raw = processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
        return raw, text_lines(raw)
    return predict


def trocr(args, rows):
    import torch
    from PIL import Image
    from transformers import RobertaTokenizer, TrOCRProcessor, ViTImageProcessor, VisionEncoderDecoderModel
    boxes = {}
    for f in args.boxes:
        for line in Path(f).read_text().splitlines():
            b = json.loads(line)
            boxes[b["key"]] = b["boxes"]
    # AutoTokenizer cannot load this repo's vocab/merges in transformers 5, so build the processor explicitly
    processor = TrOCRProcessor(image_processor=ViTImageProcessor.from_pretrained("microsoft/trocr-large-handwritten"),
                               tokenizer=RobertaTokenizer.from_pretrained("microsoft/trocr-large-handwritten"))
    model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-large-handwritten").to("cuda").eval()

    def predict(r):
        with Image.open(r["image"]) as src:
            image = src.convert("RGB")
        crops = []
        for b in sorted(boxes.get(r["key"], []), key=lambda b: b["bbox"][1]):
            x0, y0, x1, y1 = b["bbox"]
            x0, y0, x1, y1 = max(0, x0), max(0, y0), min(image.width, x1), min(image.height, y1)
            if x1 - x0 > 4 and y1 - y0 > 4:
                crops.append(image.crop((x0, y0, x1, y1)))
        if not crops:
            return "", []
        pixels = processor(images=crops, return_tensors="pt").pixel_values.to("cuda")
        with torch.inference_mode():
            ids = model.generate(pixels, max_new_tokens=64, num_beams=1)
        lines = [t.strip() for t in processor.batch_decode(ids, skip_special_tokens=True)]
        return json.dumps(lines, ensure_ascii=False), [l for l in lines if l]
    return predict


def easyocr_engine(args, rows):
    import easyocr
    reader = easyocr.Reader(["en"], gpu=__import__("torch").cuda.is_available())

    def predict(r):
        result = reader.readtext(str(r["image"]), paragraph=False)  # [(box, text, conf)]
        result.sort(key=lambda t: (sum(p[1] for p in t[0]) / 4, t[0][0][0]))
        return json.dumps([[t[1], float(t[2])] for t in result], ensure_ascii=False), group_lines(result)
    return predict


def group_lines(result) -> list[str]:
    """Word boxes -> text lines: boxes whose vertical centres are within half a box height share a line."""
    lines = []
    for box, text, _ in result:
        ys = [p[1] for p in box]
        cy, h = sum(ys) / 4, max(ys) - min(ys)
        if lines and abs(lines[-1][0] - cy) < 0.5 * max(h, lines[-1][1]):
            lines[-1][2].append((box[0][0], text))
        else:
            lines.append([cy, h, [(box[0][0], text)]])
    return [" ".join(t for _, t in sorted(words)) for _, _, words in lines]


def paddleocr_engine(args, rows):
    from paddleocr import PaddleOCR
    ocr = PaddleOCR(lang="en", use_doc_orientation_classify=False, use_doc_unwarping=False, use_textline_orientation=False,
                    enable_mkldnn=False)  # Paddle 3.3 oneDNN path fails on CPU

    def predict(r):
        res = ocr.predict(str(r["image"]))[0]
        result = [(list(map(tuple, poly)), text, score) for poly, text, score in
                  zip(res["rec_polys"], res["rec_texts"], res["rec_scores"])]
        result.sort(key=lambda t: (sum(p[1] for p in t[0]) / 4, t[0][0][0]))
        return json.dumps([[t[1], float(t[2])] for t in result], ensure_ascii=False), group_lines(result)
    return predict


def extract(args, rows):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    ocr = {json.loads(l)["key"]: json.loads(l) for l in args.ocr_file.read_text().splitlines() if l.strip()}
    tok = AutoTokenizer.from_pretrained(args.llm)
    model = AutoModelForCausalLM.from_pretrained(args.llm, dtype=torch.bfloat16, device_map="auto").eval()

    def predict(r):
        text = "\n".join(ocr[r["key"]]["full_text"])
        ids = tok.apply_chat_template([{"role": "user", "content": EXTRACT_PROMPT + text}], add_generation_prompt=True,
                                      enable_thinking=False, return_tensors="pt", return_dict=True).to(model.device)
        with torch.inference_mode():
            out = model.generate(**ids, max_new_tokens=256, do_sample=False)
        return tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip(), []
    return predict


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("engine", choices=("vlm", "trocr", "easyocr", "paddleocr", "extract"))
    parser.add_argument("--system", help="vlm: one of " + ", ".join(VLMS))
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--boxes", nargs="+", default=[], help="trocr: JSONL box files ({key, boxes: [{bbox}]})")
    parser.add_argument("--ocr-file", type=Path, help="extract: an OCR output file of the same split")
    parser.add_argument("--llm", default="Qwen/Qwen3-8B")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    args = parser.parse_args()
    rows = records(args.annotations)[args.shard_index::args.num_shards]
    if args.limit:
        rows = rows[:args.limit]
    engine = {"vlm": vlm, "trocr": trocr, "easyocr": easyocr_engine, "paddleocr": paddleocr_engine, "extract": extract}
    run(rows, args.output, engine[args.engine](args, rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
