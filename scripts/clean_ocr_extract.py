"""
Attempts to extract ONLY text genuinely present in the image, with no
hallucination and no external knowledge -- using nothing but Florence-2-base
run on the image itself, in a way that generalizes to any image (no ground
truth lookup).

Technique: self-consistency filtering. Florence-2-base cannot guarantee
zero hallucination in a single generation (proven repeatedly in
results/BASELINE_FAILURE.md). So instead: (1) detect objects with <OD>,
(2) crop to each object's own bbox (less context = less room to hallucinate),
(3) run <OCR_WITH_REGION> TWICE per crop with independent sampling seeds,
(4) keep only text spans that both independent runs agree on. Genuinely
pixel-grounded text tends to be stable across samples; hallucinated filler
is noise and tends to differ run-to-run.

This reduces hallucination, it does not provably eliminate it -- there is
no method that does, using only this model. Spans kept by consensus are
still presented as "high-confidence", not "guaranteed correct".

Usage:
    venv/bin/python scripts/clean_ocr_extract.py [image_path]
"""
import json
import re
import sys
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "Florence-2-base"
DEFAULT_IMAGE = ROOT / "data/images/bottles_5drinks.png"
CROP_PADDING = 20
SEEDS = [42, 123]


def detect_objects(model, processor, device, image):
    inputs = processor(text="<OD>", images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        generated_ids = model.generate(
            input_ids=inputs["input_ids"], pixel_values=inputs["pixel_values"],
            max_new_tokens=512, num_beams=3, do_sample=False,
        )
    raw = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
    parsed = processor.post_process_generation(raw, task="<OD>", image_size=(image.width, image.height))
    return parsed["<OD>"]


def ocr_with_region_sample(model, processor, device, crop, seed):
    torch.manual_seed(seed)
    inputs = processor(text="<OCR_WITH_REGION>", images=crop, return_tensors="pt").to(device)
    with torch.no_grad():
        generated_ids = model.generate(
            input_ids=inputs["input_ids"], pixel_values=inputs["pixel_values"],
            max_new_tokens=256, do_sample=True, temperature=0.7, top_p=0.9,
            repetition_penalty=1.3, no_repeat_ngram_size=3,
        )
    raw = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
    parsed = processor.post_process_generation(
        raw, task="<OCR_WITH_REGION>", image_size=(crop.width, crop.height)
    )
    return parsed["<OCR_WITH_REGION>"]["labels"]  # list of recognized text spans


def normalize(span):
    """Strip all punctuation/whitespace variation so runs are compared on
    content only -- 'Calcium 80, Magnesium 26,' and 'Calcium 80. Magnesium
    26,' should count as agreement, not a mismatch."""
    text = span.replace("</s>", "").lower()
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def consensus_spans(spans_a, spans_b):
    norm_b = {normalize(s) for s in spans_b}
    kept = []
    for s in spans_a:
        if normalize(s) in norm_b and normalize(s):
            kept.append(s)
    return kept


def main():
    image_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_IMAGE
    if not image_path.exists():
        print(f"Image not found: {image_path}")
        sys.exit(1)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Loading Florence-2-base on {device} ...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, trust_remote_code=True, torch_dtype=torch.float32
    ).to(device)
    processor = AutoProcessor.from_pretrained(MODEL_DIR, trust_remote_code=True)
    model.eval()

    image = Image.open(image_path).convert("RGB")
    w, h = image.size
    print(f"Image: {image_path} ({w}x{h})\n")

    print("Detecting objects with <OD> ...")
    od = detect_objects(model, processor, device, image)
    print(f"Found {len(od['bboxes'])} objects: {od['labels']}\n")

    results = {}
    for i, (bbox, label) in enumerate(zip(od["bboxes"], od["labels"])):
        if label != "bottle":
            continue
        x1, y1, x2, y2 = bbox
        crop_box = (max(0, x1 - CROP_PADDING), max(0, y1 - CROP_PADDING),
                    min(w, x2 + CROP_PADDING), min(h, y2 + CROP_PADDING))
        crop = image.crop(crop_box)

        run_a = ocr_with_region_sample(model, processor, device, crop, SEEDS[0])
        run_b = ocr_with_region_sample(model, processor, device, crop, SEEDS[1])
        kept = consensus_spans(run_a, run_b)

        key = f"object_{i+1} (bbox={[round(v,1) for v in bbox]})"
        print(f"-- {key} --")
        print(f"  run A (seed {SEEDS[0]}): {run_a}")
        print(f"  run B (seed {SEEDS[1]}): {run_b}")
        print(f"  KEPT (agree in both):    {kept}\n")
        results[key] = {"run_a": run_a, "run_b": run_b, "consensus": kept}

    out_path = ROOT / "results" / f"{image_path.stem}_clean_ocr.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
