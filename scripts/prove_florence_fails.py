"""
Demonstration for review: give Florence-2-base an image plus a complex,
multi-stage reasoning prompt, and show that it cannot answer -- across
every test case, not just one.

For each case it feeds ONLY the image and the question (no task token, no
knowledge base, no helper stages) -- i.e. exactly what a user would do --
and reports what came back.

    venv/bin/python scripts/prove_florence_fails.py

Writes results/FLORENCE_FAILS_ALL_CASES.json
"""
import json
import re
import sys
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_image import CASES, dequantize_loc_tokens, load_model  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "results/FLORENCE_FAILS_ALL_CASES.json"

# Words that would indicate an actual decision was made, per case.
ANSWER_WORDS = re.compile(
    r"\b(evian|sprite|coca|cola|fanta|water|knife|hammer|snips|cutter|"
    r"purity|berry|boost|splash|tea)\b",
    re.IGNORECASE,
)


def main():
    model, processor, device = load_model()
    rows = []

    for i, case in enumerate(CASES, 1):
        image_path = case["image"]
        if not image_path.exists():
            print(f"[{i}] SKIP -- image not found: {image_path}")
            continue

        image = Image.open(image_path).convert("RGB")
        question = case["question"]

        inputs = processor(text=question, images=image, return_tensors="pt").to(device)
        with torch.no_grad():
            generated_ids = model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=1024,
                num_beams=3,
                do_sample=False,
            )
        raw = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]

        # What did it actually give back?
        loc_bins = re.findall(r"<loc_(\d+)>", raw)
        text_only = re.sub(r"<[^>]*>", "", raw).strip()
        bbox = (
            dequantize_loc_tokens([int(v) for v in loc_bins[:4]], (image.width, image.height))
            if len(loc_bins) >= 4
            else None
        )
        # Does the text contain anything beyond an echo of the question itself?
        question_words = set(re.findall(r"[a-z]+", question.lower()))
        novel = [w for w in re.findall(r"[A-Za-z]+", text_only) if w.lower() not in question_words]
        named_object = bool(ANSWER_WORDS.search(text_only))

        print("\n" + "=" * 72)
        print(f"[{i}] {image_path.name}")
        print("=" * 72)
        print(f"Prompt given to Florence-2-base:\n  \"{question}\"")
        print(f"\nRaw output:\n  {raw}")
        print(f"\nText content (tokens stripped):\n  {text_only!r}")
        print(f"  -> words not simply echoed from the question: {novel if novel else 'NONE'}")
        print(f"  -> names a specific object from the image:    {'YES' if named_object else 'NO'}")
        print(f"  -> emitted a bounding box:                    "
              f"{[round(v, 1) for v in bbox] if bbox else 'none'}")
        print(f"\nVERDICT: {'ANSWERED' if named_object else 'NO ANSWER -- echoed the question and pointed at a region'}")

        rows.append({
            "image": image_path.name,
            "question": question,
            "raw_output": raw,
            "text_only": text_only,
            "novel_words": novel,
            "named_object": named_object,
            "bbox": bbox,
            "verdict": "ANSWERED" if named_object else "NO ANSWER",
        })

    failed = sum(1 for r in rows if r["verdict"] == "NO ANSWER")
    print("\n" + "=" * 72)
    print(f"SUMMARY: Florence-2-base produced no answer in {failed} of {len(rows)} cases.")
    print("=" * 72)

    OUT_PATH.write_text(json.dumps(rows, indent=2))
    print(f"\nSaved to {OUT_PATH}")


if __name__ == "__main__":
    main()
