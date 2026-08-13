"""
Investigates WHY <OCR> degenerates into a "Compound/compound" repetition
loop after genuine label text is exhausted. Tests the hypothesis that this
is standard beam-search text degeneration (no repetition_penalty /
no_repeat_ngram_size set), not a one-off fluke -- by re-running <OCR> with
those safeguards enabled and comparing.
"""
import json
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "Florence-2-base"
IMAGE_PATH = ROOT / "data/images/bottles_5drinks.png"
OUT_PATH = ROOT / "results/ocr_repetition_experiment.json"


def run(model, processor, device, image, gen_kwargs, label):
    inputs = processor(text="<OCR>", images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        generated_ids = model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            **gen_kwargs,
        )
    raw_text = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
    n_tokens = generated_ids.shape[1]
    print(f"\n=== {label} (gen_kwargs={gen_kwargs}) ===")
    print(f"Generated {n_tokens} tokens.")
    print(raw_text)
    return {"label": label, "gen_kwargs": gen_kwargs, "num_tokens": n_tokens, "raw_text": raw_text}


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, trust_remote_code=True, torch_dtype=torch.float32
    ).to(device)
    processor = AutoProcessor.from_pretrained(MODEL_DIR, trust_remote_code=True)
    model.eval()
    image = Image.open(IMAGE_PATH).convert("RGB")

    results = []
    results.append(run(
        model, processor, device, image,
        dict(max_new_tokens=1024, num_beams=3, do_sample=False),
        "baseline (original run, no anti-repetition safeguards)",
    ))
    results.append(run(
        model, processor, device, image,
        dict(max_new_tokens=1024, num_beams=3, do_sample=False,
             repetition_penalty=1.3, no_repeat_ngram_size=3),
        "with repetition_penalty=1.3 + no_repeat_ngram_size=3",
    ))

    OUT_PATH.write_text(json.dumps(results, indent=2))
    print(f"\nSaved to {OUT_PATH}")


if __name__ == "__main__":
    main()
