import json
import random
from pathlib import Path

from datasets import load_dataset

from analyze_image import (
    load_model,
    section_1_perception,
    section_2_direct_florence,
    section_3_pipeline_a_without_phi2,
    section_4_pipeline_b_with_phi2,
    analyse_failure_modes,
)

ROOT = Path(__file__).resolve().parent.parent

RESULTS_DIR = ROOT / "results" / "textvqa"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

NUM_SAMPLES = 10
SEED = 42


def run_sample(sample, model, processor, device):
    image = sample["image"].convert("RGB")
    question = sample["question"]

    raw_perception, consolidation, candidates, vkb, vkb_text = (
        section_1_perception(
            model,
            processor,
            device,
            image
        )
    )

    direct = section_2_direct_florence(
        model,
        processor,
        device,
        image,
        question,
        vkb
    )

    without_phi2 = section_3_pipeline_a_without_phi2(
        vkb,
        vkb_text,
        question
    )

    with_phi2 = section_4_pipeline_b_with_phi2(
        vkb,
        vkb_text,
        question
    )

    failure_analysis = analyse_failure_modes(
        vkb,
        candidates,
        consolidation,
        with_phi2,
        (image.width, image.height)
    )

    return {
        "question_id": sample["question_id"],
        "image_id": sample["image_id"],
        "question": question,
        "ground_truth_answers": sample["answers"],

        "direct_florence": direct,
        "without_phi2": without_phi2,
        "with_phi2": with_phi2,

        "failure_analysis": failure_analysis,
    }

def main():
    print("Loading TextVQA validation dataset...")

    dataset = load_dataset(
        "facebook/textvqa",
        split="validation"
    )

    print(f"Validation samples available: {len(dataset)}")

    random.seed(SEED)

    indices = random.sample(
        range(len(dataset)),
        min(NUM_SAMPLES, len(dataset))
    )

    model, processor, device = load_model()

    all_results = []

    for run_number, idx in enumerate(indices, 1):
        sample = dataset[idx]

        print("\n" + "=" * 80)
        print(
            f"TEXTVQA SAMPLE {run_number}/{len(indices)} "
            f"(dataset index {idx})"
        )
        print("=" * 80)

        print(f"\nQuestion ID: {sample['question_id']}")
        print(f"Image ID: {sample['image_id']}")
        print(f"Question: {sample['question']}")
        print(f"Human answers: {sample['answers']}")

        try:
            result = run_sample(
                sample,
                model,
                processor,
                device
            )

            result["dataset_index"] = idx
            all_results.append(result)

        except Exception as e:
            print(f"\nERROR: {e}")

            all_results.append({
                "dataset_index": idx,
                "question_id": sample["question_id"],
                "image_id": sample["image_id"],
                "question": sample["question"],
                "ground_truth_answers": sample["answers"],
                "error": str(e),
            })

    output_path = (
        RESULTS_DIR /
        f"textvqa_{len(indices)}_results.json"
    )

    output_path.write_text(
        json.dumps(
            all_results,
            indent=2,
            default=str
        )
    )

    print("\n" + "=" * 80)
    print(f"Saved results to:\n{output_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()

