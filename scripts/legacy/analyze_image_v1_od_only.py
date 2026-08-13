"""
Ablation experiment: does adding Phi-2 as a semantic reasoning layer let a
Florence-2-base perception stack answer multi-stage complex visual tasks?

    venv/bin/python scripts/analyze_image.py            # numbered menu, pick a case
    venv/bin/python scripts/analyze_image.py 2          # run case 2 directly
    venv/bin/python scripts/analyze_image.py IMG.png "Q"  # manual image/question

Two pipelines are compared. The ONLY conceptual difference between them is
Phi-2 -- everything upstream is computed once and shared verbatim:

    PIPELINE A (Section 3)            PIPELINE B (Section 4)
    ----------------------            ----------------------
    Image                             Image
      -> Florence-2-base                -> Florence-2-base
      -> OD + OCR + captions            -> OD + OCR + captions
      -> Visual Knowledge Base          -> the SAME Visual Knowledge Base
      -> (no reasoning module)          -> Phi-2 semantic reasoning
      -> answer or honest failure       -> answer or honest failure

Section 2 keeps a third, weaker baseline: the complex question handed
straight to Florence-2-base with no task token and no knowledge base.

Ground rules enforced by this file:
  * Python never performs semantic reasoning. It parses model output,
    formats the knowledge base, and checks that a selected object ID really
    exists. It never decides what is edible, drinkable, safe, or suitable.
  * No bounding-box reasoning. Boxes are used only to crop for OCR and are
    kept out of the knowledge base, out of both pipelines, and out of every
    answer. No distances, no leftmost/rightmost, no geometry.
  * Nothing is repaired, cherry-picked, or hard-coded. Failures print as
    failures; raw model output is preserved in the saved JSON.

Results go to results/<image_stem>_full_analysis.json.
See results/BASELINE_FAILURE.md for the whole-image <OCR> failure that
motivated the per-object consensus extraction used here.
"""
import json
import os
import re
import sys
from contextlib import contextmanager
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "Florence-2-base"
SLM_PATH = ROOT / "phi_2/phi-2.Q4_K_M.gguf"
CROP_PADDING = 20
CONSENSUS_SEEDS = [42, 123]

# A short Florence <CAPTION> per detected crop. Perception only, identical
# for both pipelines. Set False to reduce Section 1 runtime -- objects whose
# OCR is empty then carry only their detection label.
INCLUDE_CROP_CAPTION = True

CASES = [
    {
        "label": "Bottles -- cheapest drink that quenches thirst",
        "image": ROOT / "data/images/bottles_5drinks.png",
        "question": "Suggest the cheapest drink that can quench my thirst.",
    },
    {
        "label": "Expired beverages -- safe, sealed, not expired",
        "image": ROOT / "data/images/expired_beverage.png",
        "question": "Find a safe beverage that is sealed and not expired.",
    },
    {
        "label": "Tools -- lowest-priced tool that can safely cut cardboard",
        "image": ROOT / "data/images/tools.png",
        "question": "Find the lowest-priced tool that can safely cut cardboard.",
    },
    {
        "label": "Food -- edible item without visible allergens",
        "image": ROOT / "data/images/allergens_items.png",
        "question": "Find an edible item that does not contain visible allergens.",
    },
    {
        "label": "Tools -- suitable tool for tightening a screw",
        "image": ROOT / "data/images/closest_tool_tight_screw.png",
        "question": "Choose a suitable tool for tightening a screw.",
    },
]

WHOLE_IMAGE_TASKS = [
    ("<CAPTION>", "Short caption", {}),
    ("<DETAILED_CAPTION>", "Detailed caption", {}),
    ("<MORE_DETAILED_CAPTION>", "Most detailed caption", {}),
    ("<DENSE_REGION_CAPTION>", "Per-region captions", {}),
]

RULE = "=" * 70


def header(title):
    print("\n" + RULE)
    print(title)
    print(RULE)


@contextmanager
def quiet_c_stderr():
    """ggml/llama.cpp writes its Metal-kernel and timing logs straight to file
    descriptor 2, below Python's sys.stderr -- so redirect the fd itself.
    Restored in `finally`, so real tracebacks still print normally."""
    saved, devnull = os.dup(2), os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, 2)
        yield
    finally:
        os.dup2(saved, 2)
        os.close(devnull)
        os.close(saved)


def load_model():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Loading Florence-2-base on {device} ...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, trust_remote_code=True, torch_dtype=torch.float32
    ).to(device)
    processor = AutoProcessor.from_pretrained(MODEL_DIR, trust_remote_code=True)
    model.eval()
    return model, processor, device


def run_task(model, processor, device, image, task_token, extra_kwargs, max_new_tokens=512):
    inputs = processor(text=task_token, images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        generated_ids = model.generate(
            input_ids=inputs["input_ids"], pixel_values=inputs["pixel_values"],
            max_new_tokens=max_new_tokens, num_beams=3, do_sample=False, **extra_kwargs,
        )
    raw_text = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
    parsed = processor.post_process_generation(
        raw_text, task=task_token, image_size=(image.width, image.height)
    )
    return parsed[task_token], raw_text


def dequantize_loc_tokens(loc_bins, image_size):
    """Florence emits <loc_N> bins in a 0-1000 grid; map them back to pixels.
    Used only to REPORT what the Section 2 baseline emitted -- no pipeline
    consumes these coordinates."""
    width, height = image_size
    size_per_bin_w, size_per_bin_h = width / 1000, height / 1000
    x1, y1, x2, y2 = loc_bins
    return [(x1 + 0.5) * size_per_bin_w, (y1 + 0.5) * size_per_bin_h,
            (x2 + 0.5) * size_per_bin_w, (y2 + 0.5) * size_per_bin_h]


# ---------------------------------------------------------------------------
# FLORENCE-2 PERCEPTION -- run once, shared byte-for-byte by both pipelines.
# ---------------------------------------------------------------------------

def per_object_extraction(model, processor, device, image, od_result):
    """For each <OD> detection: crop it, read text off the crop twice under
    independent sampling seeds, and keep only the spans both runs agree on.
    Optionally caption the crop.

    Objects are never dropped -- one whose OCR comes back empty stays in the
    list with an empty string, because absence of text is itself evidence."""
    w, h = image.size
    objects = []
    for i, (bbox, label) in enumerate(zip(od_result["bboxes"], od_result["labels"])):
        x1, y1, x2, y2 = bbox
        crop_box = (max(0, x1 - CROP_PADDING), max(0, y1 - CROP_PADDING),
                    min(w, x2 + CROP_PADDING), min(h, y2 + CROP_PADDING))
        crop = image.crop(crop_box)

        runs = []
        for seed in CONSENSUS_SEEDS:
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
            runs.append(parsed["<OCR_WITH_REGION>"]["labels"])

        def norm(span):
            return re.sub(r"[^a-z0-9]+", " ", span.replace("</s>", "").lower()).strip()

        norm_b = {norm(s) for s in runs[1]}
        consensus = [s for s in runs[0] if norm(s) in norm_b and norm(s)]
        consensus_text = " ".join(
            s.replace("</s>", "").strip() for s in consensus if s.replace("</s>", "").strip()
        )

        caption = ""
        if INCLUDE_CROP_CAPTION:
            cap, _ = run_task(model, processor, device, crop, "<CAPTION>", {}, max_new_tokens=64)
            caption = cap.strip() if isinstance(cap, str) else ""

        objects.append({
            "id": i + 1,
            "label": label,
            "ocr": consensus_text,
            "caption": caption,
            # Kept as raw perception evidence for the JSON record only. It is
            # NOT copied into the Visual Knowledge Base and no pipeline reads it.
            "bbox": bbox,
        })
    return objects


def build_vkb(objects):
    """Visual Knowledge Base: the perception facts, minus geometry.

    Dropping `bbox` here is what makes the bounding-box exclusion structural
    rather than a promise -- neither pipeline is handed coordinates at all."""
    return [{"id": o["id"], "label": o["label"], "ocr": o["ocr"], "caption": o["caption"]}
            for o in objects]


def render_vkb(vkb):
    """The single textual form of the VKB. Pipeline A prints it; Pipeline B
    prints it and sends this exact string to Phi-2."""
    lines = []
    for entry in vkb:
        lines.append(f"Object {entry['id']}:")
        lines.append(f"  label: {entry['label']}")
        lines.append(f"  OCR: {entry['ocr'] if entry['ocr'] else 'none'}")
        if entry["caption"]:
            lines.append(f"  caption: {entry['caption']}")
    return "\n".join(lines)


def section_1_perception(model, processor, device, image):
    header("SECTION 1 - FLORENCE-2 PERCEPTION")

    scene = {}
    print("\nScene-level Florence tasks:")
    for task_token, label, extra_kwargs in WHOLE_IMAGE_TASKS:
        output, _ = run_task(model, processor, device, image, task_token, extra_kwargs)
        scene[task_token] = output
        print(f"\n  [{task_token}] {label}")
        print("  " + (output if isinstance(output, str) else json.dumps(output)))

    od_result, _ = run_task(model, processor, device, image, "<OD>", {})
    print("\nDetected Objects [<OD>]:")
    if od_result["labels"]:
        for i, label in enumerate(od_result["labels"], 1):
            print(f"  {i}. {label}")
    else:
        print("  none -- Florence detected no objects")

    print(f"\nOCR [<OCR_WITH_REGION>] per detected object, consensus of seeds "
          f"{CONSENSUS_SEEDS}:")
    objects = per_object_extraction(model, processor, device, image, od_result)
    for o in objects:
        print(f"  Object {o['id']} ({o['label']}): "
              f"{o['ocr'] if o['ocr'] else 'none (nothing survived consensus filtering)'}")

    vkb = build_vkb(objects)
    vkb_text = render_vkb(vkb)
    print("\nVisual Knowledge Base:\n")
    print(vkb_text if vkb_text else "  (empty -- Florence perceived no objects)")

    return {"whole_image": scene, "od": od_result, "objects": objects}, vkb, vkb_text


# ---------------------------------------------------------------------------
# SECTION 2 -- weakest baseline: complex question straight into Florence.
# ---------------------------------------------------------------------------

def section_2_direct_florence(model, processor, device, image, question):
    header("SECTION 2 - DIRECT FLORENCE-2 BASELINE")
    print(f"\nPrompt sent directly to Florence:\n\"{question}\"")

    inputs = processor(text=question, images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        generated_ids = model.generate(
            input_ids=inputs["input_ids"], pixel_values=inputs["pixel_values"],
            max_new_tokens=1024, num_beams=3, do_sample=False,
        )
    raw = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]

    loc_bins = re.findall(r"<loc_(\d+)>", raw)
    text_only = re.sub(r"<[^>]*>", "", raw).strip()
    bbox = (dequantize_loc_tokens([int(v) for v in loc_bins[:4]], (image.width, image.height))
            if len(loc_bins) >= 4 else None)

    print(f"\nRaw Florence output:\n{raw}")
    print(f"\nText content (tokens stripped): {text_only!r}")
    print(f"Coordinate tokens emitted: {len(loc_bins)}"
          f"{' (first box decodes to ' + str([round(v, 1) for v in bbox]) + ')' if bbox else ''}")

    # Purely lexical: did the output name anything the question did not already
    # contain? This is string comparison, not a judgement about the answer.
    asked = set(re.findall(r"[a-z]+", question.lower()))
    novel = [w for w in re.findall(r"[A-Za-z]+", text_only) if w.lower() not in asked]

    if novel:
        status = "success"
        verdict = "TASK-LEVEL RESPONSE RETURNED"
        note = f"Output contains words not present in the question: {novel}"
    else:
        status = "failure"
        verdict = "NO TASK-LEVEL ANSWER"
        note = ("Florence returned grounding-style output instead of a task-level response."
                if loc_bins else
                "Florence returned only the task echoed back, naming no object.")

    print(f"\nVerdict:\n{verdict}")
    print(f"\n{note}")

    return {"prompt": question, "raw_output": raw, "text_only": text_only,
            "coordinate_tokens": len(loc_bins), "decoded_bbox": bbox,
            "novel_words": novel, "answer": text_only if novel else None,
            "verdict": verdict, "note": note, "status": status}


# ---------------------------------------------------------------------------
# SECTION 3 -- PIPELINE A: Florence-2 WITHOUT Phi-2.
#
# There is deliberately no reasoning module here and no rule-based stand-in
# for one. The only test applied is structural -- how many objects does the
# VKB contain -- which involves no interpretation of the task text and no
# knowledge about what any object is for.
# ---------------------------------------------------------------------------

def section_3_pipeline_a_without_phi2(vkb, vkb_text, question):
    header("SECTION 3 - PIPELINE A: FLORENCE-2 WITHOUT PHI-2")
    print("\nVisual Knowledge Base:\n")
    print(vkb_text if vkb_text else "  (empty)")
    print(f"\nQuestion:\n\"{question}\"")
    print("\nPhi-2:\nDISABLED")

    if not vkb:
        reason = ("Florence perception produced no objects, so the Visual Knowledge "
                  "Base is empty and there is nothing to report.")
    else:
        reason = (f"The Visual Knowledge Base lists {len(vkb)} object(s) with their "
                  f"labels and any text read off them. Determining which of them, if "
                  f"any, satisfies the task requires interpreting the natural-language "
                  f"task against what each object is and does. That is semantic "
                  f"reasoning, the module disabled in this pipeline, and no rule-based "
                  f"substitute is used.")

    # Note there is no branch that can succeed. That is the structural claim
    # this ablation makes, not a shortcut: relating ANY object to the task --
    # even when only one was perceived -- is a semantic judgement, and this
    # pipeline has nothing that can make one. Perception is reported in full
    # above; only the task-level answer is withheld.
    print("\nResult:\nNO TASK-LEVEL ANSWER")
    print(f"\nReason:\n{reason}")

    return {"visual_kb": vkb_text, "phi2_enabled": False, "answer": None,
            "objects_perceived": len(vkb), "failure_reason": reason,
            "status": "failure"}


# ---------------------------------------------------------------------------
# SECTION 4 -- PIPELINE B: Florence-2 + Phi-2.
#
# Phi-2 is the entire reasoning layer: it interprets the task, decides which
# objects qualify, and makes the final selection. Python only builds the
# prompt, parses two lines out of the reply, and checks that the chosen ID
# exists in the VKB. No repair, no fallback, no second guess.
#
# The few-shot examples use domains that appear in no test case, so no answer
# can leak in through the prompt. One example ends in "none" so the model is
# shown that declining to answer is permitted.
# ---------------------------------------------------------------------------

# The "Answer: Object N" wording is deliberate. With "Selected Object: N",
# phi-2 reliably emitted a blank where the number belonged -- it wrote the
# reasoning but never the ID, so every run parsed as a failure. Anchoring the
# slot with the word "Object", which already appears throughout the knowledge
# base, fixes that. This is a formatting fix so the reply is parseable at all;
# the prompt was not tuned toward any particular answer.
PHI2_FEWSHOT = """Instruct: Choose the single object that best satisfies the task. \
Reply with one line "Answer: Object N" then one line "Reasoning:". If nothing satisfies \
the task, answer "Answer: none".

Objects:
Object 1:
  label: notebook
  OCR: NOTEBOOK 120 PAGES $4.50
Object 2:
  label: pen
  OCR: GEL PEN BLUE INK $1.20
Object 3:
  label: stapler
  OCR: none

Task: Find the cheapest item I can write with.
Answer: Object 2
Reasoning: A pen is made for writing and $1.20 is the lowest price of any writing item here.

Objects:
Object 1:
  label: houseplant
  OCR: none
Object 2:
  label: picture frame
  OCR: none

Task: Find something I can use to send a letter.
Answer: none
Reasoning: Neither a houseplant nor a picture frame can carry a letter.

Objects:
"""


def resolve_named_object(name, vkb):
    """Phi-2 sometimes answers with an object's name ("Sprite") instead of its
    number. Find which knowledge-base record it was referring to by literal
    string matching over the Florence-derived text.

    This resolves a REFERENCE, it does not make a decision: Phi-2 has already
    chosen. Every matching ID is returned, so an ambiguous name stays visible
    as ambiguity instead of being silently narrowed to one object."""
    key = re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()
    if not key:
        return []
    hits = []
    for entry in vkb:
        haystack = re.sub(
            r"[^a-z0-9]+", " ",
            f"{entry['label']} {entry['ocr']} {entry['caption']}".lower()
        )
        if key in haystack:
            hits.append(entry["id"])
    return hits


def parse_phi2_answer(raw, vkb):
    """Parse Phi-2's reply and locate the object it names. Returns
    (object_id|None, reasoning, resolution, status, failure_reason).

    Everything here is string handling. The two checks Python performs --
    does this ID exist, does this name refer to exactly one record -- are
    questions about the knowledge base, not about the task. Whether the
    chosen object is a *good* answer is left in the reasoning line for the
    reader to judge."""
    valid_ids = {e["id"] for e in vkb}
    # [^\S\n]* keeps each capture on its own line -- plain \s* would step over
    # the newline and let a blank "Answer:" swallow the "Reasoning:" line.
    r = re.search(r"reasoning\s*:[^\S\n]*([^\n]*)", raw, re.I)
    reasoning = r.group(1).strip() if r else ""

    m = re.search(r"answer\s*:[^\S\n]*([^\n]*)", raw, re.I)
    answer_text = m.group(1).strip().strip(".").strip() if m else ""
    if not answer_text:
        return None, reasoning, None, "failure", \
            "Phi-2 produced no parseable 'Answer:' line."

    if re.fullmatch(r"(none|no|nothing|n/a)", answer_text, re.I):
        return None, reasoning, None, "failure", \
            "Phi-2 reported that no object in the Visual Knowledge Base satisfies the task."

    # Phi-2 sometimes writes the word but omits the number after it.
    if re.fullmatch(r"object", answer_text, re.I):
        return None, reasoning, None, "failure", \
            "Phi-2 wrote 'Answer: Object' but gave no object number."

    id_match = re.match(r"(?:object\s*)?(\d+)\b", answer_text, re.I)
    if id_match:
        obj_id, resolution = int(id_match.group(1)), "explicit object ID"
    else:
        hits = resolve_named_object(answer_text, vkb)
        if not hits:
            return None, reasoning, None, "failure", \
                (f"Phi-2 answered {answer_text!r}, which matches no object in the "
                 f"Visual Knowledge Base.")
        if len(hits) > 1:
            return None, reasoning, None, "failure", \
                (f"Phi-2 answered {answer_text!r}, which matches Objects "
                 f"{hits} in the Visual Knowledge Base. The reference is ambiguous "
                 f"and is not guessed at.")
        obj_id, resolution = hits[0], f"resolved by name from {answer_text!r}"

    if obj_id not in valid_ids:
        return None, reasoning, None, "failure", \
            (f"Phi-2 selected Object {obj_id}, which does not exist in the Visual "
             f"Knowledge Base (valid IDs: {sorted(valid_ids)}).")

    return obj_id, reasoning, resolution, "success", None


def section_4_pipeline_b_with_phi2(vkb, vkb_text, question):
    header("SECTION 4 - PIPELINE B: FLORENCE-2 + PHI-2")
    print("\nVisual Knowledge Base:\n")
    print(vkb_text if vkb_text else "  (empty)")
    print(f"\nQuestion:\n\"{question}\"")

    if not vkb:
        reason = ("Florence perception produced no objects, so Phi-2 was given no "
                  "evidence to reason over.")
        print(f"\nResult:\nNO TASK-LEVEL ANSWER\n\nReason:\n{reason}")
        return {"visual_kb": vkb_text, "phi2_enabled": True, "phi2_prompt": None,
                "phi2_raw_output": None, "answer_object": None, "answer_text": None,
                "reasoning": None, "status": "failure", "failure_reason": reason}

    prompt = f"{PHI2_FEWSHOT}{vkb_text}\n\nTask: {question}\nAnswer:"
    with quiet_c_stderr():
        out = get_llm()(prompt, max_tokens=160, temperature=0.0,
                        stop=["\n\n", "Instruct:", "Objects:", "Task:"])
    completion = out["choices"][0]["text"]
    raw = ("Answer:" + completion).strip()

    print("\nPhi-2 raw output:")
    print(raw)

    obj_id, reasoning, resolution, status, failure_reason = parse_phi2_answer(raw, vkb)

    if status != "success":
        print("\nResult:\nPHI-2 FAILED TO PRODUCE A VALID ANSWER")
        print(f"\nReason:\n{failure_reason}")
        return {"visual_kb": vkb_text, "phi2_enabled": True, "phi2_prompt": prompt,
                "phi2_raw_output": raw, "answer_object": None, "answer_text": None,
                "reasoning": reasoning or None, "id_resolution": None,
                "status": "failure", "failure_reason": failure_reason}

    entry = next(e for e in vkb if e["id"] == obj_id)
    answer_text = f"{entry['label']}" + (f" - {entry['ocr']}" if entry["ocr"] else "")
    print(f"\nSelected Object:\nObject {obj_id} - {answer_text}")
    print(f"  (object ID {resolution})")
    print(f"\nReason:\n{reasoning if reasoning else '(Phi-2 gave no reasoning line)'}")

    return {"visual_kb": vkb_text, "phi2_enabled": True, "phi2_prompt": prompt,
            "phi2_raw_output": raw, "answer_object": obj_id, "answer_text": answer_text,
            "reasoning": reasoning or None, "id_resolution": resolution,
            "status": "success", "failure_reason": None}


# ---------------------------------------------------------------------------
# SECTION 5 -- comparison. Reports whatever the three runs produced; no
# expected pattern is enforced anywhere.
# ---------------------------------------------------------------------------

def section_5_comparison(direct, without_phi2, with_phi2):
    header("SECTION 5 - COMPARISON")

    def verdict(result):
        return "SUCCESS" if result["status"] == "success" else "FAIL"

    rows = [
        ("Direct Florence-2", direct),
        ("Florence-2 without Phi-2", without_phi2),
        ("Florence-2 + Phi-2", with_phi2),
    ]
    for name, result in rows:
        print(f"\n{name}:\n{verdict(result)}")

    same_kb = without_phi2["visual_kb"] == with_phi2["visual_kb"]
    print(f"\nVisual Knowledge Base identical for both pipelines: {same_kb}")

    return {
        "direct_florence": verdict(direct),
        "without_phi2": verdict(without_phi2),
        "with_phi2": verdict(with_phi2),
        "shared_visual_kb": same_kb,
    }


_LLM = None


def get_llm():
    """phi-2, used only by Pipeline B (Section 4). Loaded lazily and once."""
    global _LLM
    if _LLM is None:
        from llama_cpp import Llama
        with quiet_c_stderr():
            _LLM = Llama(model_path=str(SLM_PATH), n_ctx=2048, verbose=False)
    return _LLM


def print_menu():
    print("Select a test case:")
    for i, case in enumerate(CASES, 1):
        print(f"  {i}. {case['label']}  [{case['image'].name}]")


def resolve_case(args):
    """Returns (image_path, question) from: a numbered case (arg or interactive
    prompt), or a manual image_path [question] override."""
    if len(args) >= 1 and args[0].isdigit():
        idx = int(args[0])
        if not (1 <= idx <= len(CASES)):
            print(f"No such case: {idx}. Choose 1-{len(CASES)}.")
            sys.exit(1)
        case = CASES[idx - 1]
        return case["image"], case["question"]

    if len(args) >= 1:
        image_path = Path(args[0])
        question = args[1] if len(args) > 1 else CASES[0]["question"]
        return image_path, question

    print_menu()
    choice = input(f"Enter a number (1-{len(CASES)}): ").strip()
    if not choice.isdigit() or not (1 <= int(choice) <= len(CASES)):
        print(f"No such case: {choice!r}. Choose 1-{len(CASES)}.")
        sys.exit(1)
    case = CASES[int(choice) - 1]
    return case["image"], case["question"]


def main():
    image_path, question = resolve_case(sys.argv[1:])

    if not image_path.exists():
        print(f"Image not found: {image_path}")
        sys.exit(1)

    model, processor, device = load_model()
    image = Image.open(image_path).convert("RGB")

    header("INPUT")
    print(f"\nImage:\n{image_path.name}  ({image.width}x{image.height})")
    print(f"\nComplex Prompt:\n\"{question}\"")

    # Florence runs once. The VKB is built once. Both pipelines below receive
    # this same `vkb_text` string -- neither can re-run perception or alter it.
    perception, vkb, vkb_text = section_1_perception(model, processor, device, image)

    direct = section_2_direct_florence(model, processor, device, image, question)
    without_phi2 = section_3_pipeline_a_without_phi2(vkb, vkb_text, question)
    with_phi2 = section_4_pipeline_b_with_phi2(vkb, vkb_text, question)
    comparison = section_5_comparison(direct, without_phi2, with_phi2)

    out_path = ROOT / "results" / f"{image_path.stem}_full_analysis.json"
    out_path.write_text(json.dumps({
        "image": str(image_path),
        "image_size": [image.width, image.height],
        "question": question,
        "florence_perception": {
            "whole_image_tasks": perception["whole_image"],
            "detected_labels": perception["od"]["labels"],
            "objects": perception["objects"],
        },
        "visual_knowledge_base": {"entries": vkb, "text": vkb_text},
        "direct_florence": direct,
        "without_phi2": without_phi2,
        "with_phi2": with_phi2,
        "comparison": comparison,
    }, indent=2))
    print(f"\nSaved full results to {out_path}")

    # Release phi-2 while the interpreter is still healthy; letting it be
    # collected at shutdown races module teardown and raises a noisy TypeError.
    global _LLM
    _LLM = None


if __name__ == "__main__":
    main()
