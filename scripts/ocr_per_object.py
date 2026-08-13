"""
Contrast experiment: whole-image <OCR> (results/florence2_baseline_output.json)
gives one unstructured, hallucination-prone blob. Does cropping to each
object's own bounding box FIRST, then running <OCR> per crop, let
Florence-2-base produce a structured per-object result instead?

Bboxes are taken from data/annotations/ground_truth.json -- themselves
derived from Florence-2's own <OD> detection on this image (no external
knowledge). Object names are used only as dict keys for readability; the
OCR *value* for each object is Florence-2's own unaided output on that crop.
"""
import json
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "Florence-2-base"
GROUND_TRUTH_PATH = ROOT / "data/annotations/ground_truth.json"
OUT_PATH = ROOT / "results/ocr_per_object.json"

CROP_PADDING = 20  # pixels, so label text isn't clipped at the bbox edge


def run_ocr(model, processor, device, crop):
    inputs = processor(text="<OCR>", images=crop, return_tensors="pt").to(device)
    with torch.no_grad():
        generated_ids = model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=256,
            num_beams=3,
            do_sample=False,
            repetition_penalty=1.3,
            no_repeat_ngram_size=3,
        )
    raw_text = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
    parsed = processor.post_process_generation(
        raw_text, task="<OCR>", image_size=(crop.width, crop.height)
    )
    return parsed["<OCR>"]


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, trust_remote_code=True, torch_dtype=torch.float32
    ).to(device)
    processor = AutoProcessor.from_pretrained(MODEL_DIR, trust_remote_code=True)
    model.eval()

    gt = json.loads(GROUND_TRUTH_PATH.read_text())["bottles_5drinks"]
    image = Image.open(ROOT / gt["image"]).convert("RGB")
    w, h = image.size

    structured_kb = {}
    for obj in gt["objects"]:
        x1, y1, x2, y2 = obj["bbox"]
        crop_box = (
            max(0, x1 - CROP_PADDING),
            max(0, y1 - CROP_PADDING),
            min(w, x2 + CROP_PADDING),
            min(h, y2 + CROP_PADDING),
        )
        crop = image.crop(crop_box)
        ocr_text = run_ocr(model, processor, device, crop)
        structured_kb[obj["name"]] = ocr_text
        print(f"{obj['name']:22s} -> {ocr_text}")

    OUT_PATH.write_text(json.dumps(structured_kb, indent=2))
    print(f"\nSaved to {OUT_PATH}")


if __name__ == "__main__":
    main()
