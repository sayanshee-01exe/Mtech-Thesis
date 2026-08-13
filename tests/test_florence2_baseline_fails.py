"""
Proof test: Florence-2-base, given only the bottles image and the actual
free-form complex query (no task token, no external knowledge base), must
fail to produce the correct answer ("Evian Mineral Water") AND must fail to
ground that answer with a bounding box consistent with the question -- both
required by the "Hard Constraints" in sprints/v1/PRD.md (no external
knowledge; final answer must be (identity, bbox)).

This is intentionally a RED-by-design test against the naive VLM-only
approach -- it documents and locks in the capability gap that motivates the
KB + verb-filter + SLM pipeline in sprints/v1/PRD.md. It is expected to keep
passing (i.e. Florence-2 keeps failing) until/unless that baseline changes.
"""
import json
import re
from pathlib import Path

import pytest
import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "Florence-2-base"
GROUND_TRUTH_PATH = ROOT / "data/annotations/ground_truth.json"

BBOX_IOU_MATCH_THRESHOLD = 0.3  # above this, we'd consider the bbox "found the right object"


def dequantize_loc_tokens(loc_bins, image_size):
    """Mirrors Florence-2's own BoxQuantizer.dequantize (1000 bins, +0.5 offset)."""
    width, height = image_size
    size_per_bin_w = width / 1000
    size_per_bin_h = height / 1000
    x1, y1, x2, y2 = loc_bins
    return [
        (x1 + 0.5) * size_per_bin_w,
        (y1 + 0.5) * size_per_bin_h,
        (x2 + 0.5) * size_per_bin_w,
        (y2 + 0.5) * size_per_bin_h,
    ]


def iou(box_a, box_b):
    xa = max(box_a[0], box_b[0])
    ya = max(box_a[1], box_b[1])
    xb = min(box_a[2], box_b[2])
    yb = min(box_a[3], box_b[3])
    inter = max(0, xb - xa) * max(0, yb - ya)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


@pytest.fixture(scope="module")
def florence():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, trust_remote_code=True, torch_dtype=torch.float32
    ).to(device)
    processor = AutoProcessor.from_pretrained(MODEL_DIR, trust_remote_code=True)
    model.eval()
    return model, processor, device


@pytest.fixture(scope="module")
def case():
    data = json.loads(GROUND_TRUTH_PATH.read_text())["bottles_5drinks"]
    return {
        "image_path": ROOT / data["image"],
        "image_size": tuple(data["image_size"]),
        "query": data["query"],
        "expected_answer": data["expected_answer"],
        "expected_bbox": data["expected_bbox"],
        "expected_price": next(
            o["price"] for o in data["objects"] if o["name"] == data["expected_answer"]
        ),
    }


def test_florence2_base_fails_on_compound_reasoning_query(florence, case):
    model, processor, device = florence
    image = Image.open(case["image_path"]).convert("RGB")

    inputs = processor(text=case["query"], images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        generated_ids = model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=1024,
            num_beams=3,
            do_sample=False,
        )
    raw_output = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
    print(f"\nQuery: {case['query']}\nRaw Florence-2-base output: {raw_output}")

    answer_lower = raw_output.lower()
    names_correct_answer = case["expected_answer"].lower() in answer_lower
    states_correct_price = str(case["expected_price"]) in raw_output

    # The claim under test: Florence-2-base, unaided, cannot produce the
    # correct grounded decision (naming Evian Mineral Water AND its price)
    # from the free-form query alone.
    produced_correct_decision = names_correct_answer and states_correct_price
    assert not produced_correct_decision, (
        "Florence-2-base unexpectedly produced the correct answer "
        f"({case['expected_answer']}, {case['expected_price']}) unaided -- "
        "baseline failure assumption no longer holds, revisit motivation "
        "for the KB + SLM pipeline. Raw output was:\n" + raw_output
    )

    # Second requirement (per PRD Hard Constraints): the answer must be
    # grounded with a bounding box consistent with the question. Check
    # whatever bbox Florence-2 did emit against the correct object's bbox.
    loc_matches = re.findall(r"<loc_(\d+)>", raw_output)
    if len(loc_matches) >= 4:
        produced_box = dequantize_loc_tokens(
            [int(v) for v in loc_matches[:4]], case["image_size"]
        )
        overlap = iou(produced_box, case["expected_bbox"])
        print(f"Produced bbox: {produced_box} | Expected (Evian) bbox: {case['expected_bbox']} | IoU: {overlap:.3f}")
        assert overlap < BBOX_IOU_MATCH_THRESHOLD, (
            f"Florence-2-base unexpectedly grounded the correct object (IoU={overlap:.3f} "
            f"with expected bbox {case['expected_bbox']}) -- baseline failure assumption "
            "no longer holds for bbox grounding either."
        )
    else:
        print("Florence-2-base emitted no bounding box at all for the free-form query.")
