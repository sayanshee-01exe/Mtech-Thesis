"""
General-purpose inspection tool: run Florence-2-base on an image and print
everything it can extract -- OCR text, captions at three granularities,
object detection, and dense region captions -- all in one place.

Usage:
    venv/bin/python scripts/inspect_image.py [image_path]

If image_path is omitted, defaults to data/images/bottles_5drinks.png.
Also writes the full result to results/<image_stem>_inspection.json.
"""
import json
import sys
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "Florence-2-base"
DEFAULT_IMAGE = ROOT / "data/images/bottles_5drinks.png"

# (task_token, human label, extra generate() kwargs)
TASKS = [
    ("<OCR>", "OCR (raw text on the image)", dict(repetition_penalty=1.3, no_repeat_ngram_size=3)),
    ("<CAPTION>", "Short caption", {}),
    ("<DETAILED_CAPTION>", "Detailed caption", {}),
    ("<MORE_DETAILED_CAPTION>", "Most detailed caption", {}),
    ("<OD>", "Object detection (boxes + labels)", {}),
    ("<DENSE_REGION_CAPTION>", "Per-region captions", {}),
]


def run_task(model, processor, device, image, task_token, extra_kwargs):
    inputs = processor(text=task_token, images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        generated_ids = model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=512,
            num_beams=3,
            do_sample=False,
            **extra_kwargs,
        )
    raw_text = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
    parsed = processor.post_process_generation(
        raw_text, task=task_token, image_size=(image.width, image.height)
    )
    return parsed[task_token]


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
    print(f"Image: {image_path} ({image.width}x{image.height})\n")

    results = {"image": str(image_path), "image_size": [image.width, image.height]}
    for task_token, label, extra_kwargs in TASKS:
        print(f"=== {label} [{task_token}] ===")
        output = run_task(model, processor, device, image, task_token, extra_kwargs)
        if isinstance(output, str):
            print(output)
        else:
            print(json.dumps(output, indent=2))
        print()
        results[task_token] = output

    out_path = ROOT / "results" / f"{image_path.stem}_inspection.json"
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Saved full results to {out_path}")


if __name__ == "__main__":
    main()
