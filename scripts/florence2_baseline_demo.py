"""
Baseline failure demonstration: does Florence-2-base, on its own, solve
"suggest the cheapest drink that can quench my thirst" given an image of
several bottles with visible price tags?

Runs the model in two ways:
  1. The actual free-form question as the prompt (what a user would ask).
  2. Florence-2's own supported task tokens (<OCR>, <MORE_DETAILED_CAPTION>,
     <OD>), to show what perceptual info the model CAN extract even though
     it cannot combine that info into a reasoned final answer.

Outputs are written to results/florence2_baseline_output.json.
"""
import json
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor

MODEL_DIR = Path(__file__).resolve().parent.parent / "Florence-2-base"
IMAGE_PATH = Path(__file__).resolve().parent.parent / "data/images/bottles_5drinks.png"
OUT_PATH = Path(__file__).resolve().parent.parent / "results/florence2_baseline_output.json"

QUESTION = "Suggest the cheapest drink that can quench my thirst."

TASK_PROMPTS = [
    "<OCR>",
    "<MORE_DETAILED_CAPTION>",
    "<OD>",
    "<DENSE_REGION_CAPTION>",
]


def run_prompt(model, processor, device, image, prompt, task_token=None):
    inputs = processor(text=prompt, images=image, return_tensors="pt").to(device)
    t0 = time.time()
    generated_ids = model.generate(
        input_ids=inputs["input_ids"],
        pixel_values=inputs["pixel_values"],
        max_new_tokens=1024,
        num_beams=3,
        do_sample=False,
    )
    elapsed = time.time() - t0
    raw_text = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]

    parsed = None
    if task_token is not None:
        try:
            parsed = processor.post_process_generation(
                raw_text, task=task_token, image_size=(image.width, image.height)
            )
        except Exception as e:  # noqa: BLE001
            parsed = f"<post_process_generation failed: {e}>"

    return {
        "prompt": prompt,
        "raw_decoded_text": raw_text,
        "parsed_output": parsed,
        "seconds": round(elapsed, 2),
    }


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Loading Florence-2-base on {device} ...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, trust_remote_code=True, torch_dtype=torch.float32
    ).to(device)
    processor = AutoProcessor.from_pretrained(MODEL_DIR, trust_remote_code=True)
    model.eval()

    image = Image.open(IMAGE_PATH).convert("RGB")

    results = {"image": str(IMAGE_PATH), "question": QUESTION, "runs": []}

    print(f"\n=== Free-form question (no task token) ===\n{QUESTION}")
    with torch.no_grad():
        r = run_prompt(model, processor, device, image, QUESTION, task_token=None)
    print("Raw decoded output:", r["raw_decoded_text"])
    results["runs"].append({"mode": "free_form_question", **r})

    for task_token in TASK_PROMPTS:
        print(f"\n=== Task token: {task_token} ===")
        with torch.no_grad():
            r = run_prompt(model, processor, device, image, task_token, task_token=task_token)
        print("Parsed output:", r["parsed_output"])
        results["runs"].append({"mode": task_token, **r})

    OUT_PATH.parent.mkdir(exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2))
    print(f"\nSaved full results to {OUT_PATH}")


if __name__ == "__main__":
    main()
