import gc
import json
import os
import re
import sys
from contextlib import contextmanager
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

ROOT = Path(__file__).resolve().parent.parent
QWEN_DIR = ROOT / "qwen2.5-vl-3b-instruct"
PHI2_PATH = ROOT / "phi_2/phi-2.Q4_K_M.gguf"

MIN_PIXELS = 128 * 28 * 28
MAX_PIXELS = 512 * 28 * 28
MAX_IMAGE_SIDE = 1280
QWEN_OBS_TOKENS = 600
QWEN_DIRECT_TOKENS = 220
PHI2_CONTEXT = 2048
PHI2_MAX_TOKENS = 180
RULE = "=" * 78

CASES = [
    {"label": "Bottles -- cheapest drink that quenches thirst",
     "image": ROOT / "data/images/bottles_5drinks.png",
     "question": "Suggest the cheapest drink that can quench my thirst."},
    {"label": "Expired beverages -- safe, sealed, not expired",
     "image": ROOT / "data/images/expired_beverage.png",
     "question": "Find a safe beverage that is sealed and not expired."},
    {"label": "Tools -- lowest-priced tool that can safely cut cardboard",
     "image": ROOT / "data/images/tools.png",
     "question": "Find the lowest-priced tool that can safely cut cardboard."},
    {"label": "Food -- edible item without visible allergens",
     "image": ROOT / "data/images/allergens_items.png",
     "question": "Find an edible item that does not contain visible allergens."},
    {"label": "Tools -- suitable tool for tightening a screw",
     "image": ROOT / "data/images/closest_tool_tight_screw.png",
     "question": "Choose a suitable tool for tightening a screw."},
]

OBSERVATION_PROMPT = """Inspect this image and create an object-level visual inventory.

Rules:
- Do NOT answer any user task.
- Do NOT rank, recommend, compare, or choose objects.
- Do NOT infer hidden properties or object functions.
- Record only directly visible observations.
- List each distinct, clearly visible foreground object separately.
- Preserve important visible text as accurately as possible.
- If uncertain, say so instead of guessing.

Return ONLY valid JSON in this schema:
{
  "scene_summary": "short factual description",
  "objects": [
    {
      "name": "short object identity/type",
      "brand_or_label": "visible brand/label or empty string",
      "visible_text": "important visible text for this object or empty string",
      "visible_state": "directly visible state/condition or empty string",
      "description": "short factual visual description",
      "uncertainty": "uncertainty or empty string"
    }
  ]
}
Do not use markdown fences."""

PHI2_INSTRUCTION = """Instruct: You are the semantic reasoning module in a visual system.

The Visual Knowledge Base below was produced before the task was shown to the
perception model. Use only that VKB plus ordinary commonsense semantic knowledge.

You may interpret affordances, visible constraints, exclude unsuitable candidates,
and compare visible values. Do not invent image facts absent from the VKB.

Reply with exactly four lines:
Answer: Object N
Selected: <short literal identity copied from Object N>
Evidence: <short literal phrase copied from Object N>
Reasoning: <one concise explanation>

If no object can be selected reliably:
Answer: none
Selected: none
Evidence: none
Reasoning: <brief reason>

Do not output a long chain of thought.

Visual Knowledge Base:
"""

def header(title):
    print("\n" + RULE)
    print(title)
    print(RULE)

def normalize(text):
    return re.sub(r"[^a-z0-9]+", " ", str(text or "").lower()).strip()

def truncate(text, n=500):
    text = str(text or "").strip()
    return text if len(text) <= n else text[:n].rstrip() + " ..."

@contextmanager
def quiet_c_stderr():
    saved = os.dup(2)
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, 2)
        yield
    finally:
        os.dup2(saved, 2)
        os.close(devnull)
        os.close(saved)

def load_qwen():
    if not QWEN_DIR.exists():
        raise FileNotFoundError(f"Qwen folder not found: {QWEN_DIR}")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float16 if device == "mps" else torch.float32
    print(f"Loading Qwen2.5-VL-3B-Instruct on {device} ({dtype}) ...")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        QWEN_DIR, torch_dtype=dtype, low_cpu_mem_usage=True
    ).to(device)
    model.eval()
    processor = AutoProcessor.from_pretrained(
        QWEN_DIR,
        min_pixels=MIN_PIXELS,
        max_pixels=MAX_PIXELS,
        use_fast=False,
    )
    return model, processor, device

def prepare_image(path):
    image = Image.open(path).convert("RGB")
    original = image.size
    image.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE), Image.Resampling.LANCZOS)
    return image, original

def qwen_generate(model, processor, device, image, prompt, max_tokens):
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": prompt},
    ]}]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(
        text=[text], images=[image], padding=True, return_tensors="pt"
    )
    inputs = {
        k: v.to(device) if isinstance(v, torch.Tensor) else v
        for k, v in inputs.items()
    }
    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=False,
            use_cache=True,
        )
    trimmed = generated[:, inputs["input_ids"].shape[1]:]
    output = processor.batch_decode(
        trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0].strip()
    del inputs, generated, trimmed
    if device == "mps":
        torch.mps.empty_cache()
    return output

def parse_json_output(raw):
    text = raw.strip()
    text = re.sub(r"^\s*```(?:json)?\s*", "", text, flags=re.I)
    text = re.sub(r"\s*```\s*$", "", text)
    candidates = [text]
    if "{" in text and "}" in text:
        candidates.append(text[text.find("{"):text.rfind("}") + 1])
    for candidate in candidates:
        try:
            data = json.loads(candidate)
            break
        except json.JSONDecodeError:
            data = None
    if not isinstance(data, dict) or not isinstance(data.get("objects"), list):
        return {"status": "failure", "scene_summary": "", "objects": [],
                "failure_reason": "Qwen did not return parseable JSON with an objects list."}
    objects = []
    for obj in data["objects"]:
        if not isinstance(obj, dict):
            continue
        objects.append({
            "name": truncate(obj.get("name", "")),
            "brand_or_label": truncate(obj.get("brand_or_label", "")),
            "visible_text": truncate(obj.get("visible_text", "")),
            "visible_state": truncate(obj.get("visible_state", "")),
            "description": truncate(obj.get("description", "")),
            "uncertainty": truncate(obj.get("uncertainty", "")),
        })
    return {
        "status": "success" if objects else "failure",
        "scene_summary": truncate(data.get("scene_summary", "")),
        "objects": objects,
        "failure_reason": None if objects else "Qwen returned an empty object list.",
    }

def run_perception(model, processor, device, image):
    header("SECTION 1 - TASK-INDEPENDENT QWEN PERCEPTION")
    raw = qwen_generate(
        model, processor, device, image,
        OBSERVATION_PROMPT, QWEN_OBS_TOKENS
    )
    print("\nRaw Qwen structured perception:\n")
    print(raw)
    parsed = parse_json_output(raw)
    parsed["prompt"] = OBSERVATION_PROMPT
    parsed["raw_output"] = raw
    return parsed

def build_vkb(perception):
    return [
        {"id": i, **obj}
        for i, obj in enumerate(perception.get("objects", []), 1)
    ]

def render_entry(entry):
    lines = [f"Object {entry['id']}:"]
    for key in ["name", "brand_or_label", "visible_text",
                "visible_state", "description", "uncertainty"]:
        if entry.get(key):
            lines.append(f"  {key}: {entry[key]}")
    return "\n".join(lines)

def render_vkb(vkb):
    return "\n".join(render_entry(e) for e in vkb)

def run_qwen_direct(model, processor, device, image, question):
    header("SECTION 2 - QWEN DIRECT BASELINE")
    prompt = (
        "Answer the visual task directly and concisely. State the selected object "
        "and visible evidence supporting the answer.\n\nTask: " + question
    )
    raw = qwen_generate(
        model, processor, device, image, prompt, QWEN_DIRECT_TOKENS
    )
    print("\nQwen direct output:\n")
    print(raw or "(empty)")
    return {
        "prompt": prompt,
        "raw_output": raw,
        "status": "returned" if raw else "failure",
        "note": "Correctness is not decided by this inference script."
    }

def run_without_phi2(vkb_text, question):
    header("SECTION 3 - QWEN VKB WITHOUT PHI-2")
    print("\nFrozen VKB:\n")
    print(vkb_text or "(empty)")
    print(f'\nTask:\n"{question}"')
    print("\nResult: NO TASK-LEVEL ANSWER")
    reason = (
        "The semantic reasoning module is disabled. Python does not interpret "
        "the task or select an object as a rule-based substitute."
    )
    return {
        "visual_kb": vkb_text,
        "phi2_enabled": False,
        "answer": None,
        "status": "failure",
        "outcome": "no_semantic_reasoner",
        "failure_reason": reason,
    }

_LLM = None

def get_llm():
    global _LLM
    if _LLM is None:
        if not PHI2_PATH.exists():
            raise FileNotFoundError(f"Phi-2 model not found: {PHI2_PATH}")
        from llama_cpp import Llama
        with quiet_c_stderr():
            _LLM = Llama(
                model_path=str(PHI2_PATH),
                n_ctx=PHI2_CONTEXT,
                verbose=False,
            )
    return _LLM

def parse_phi2(raw):
    def grab(field):
        m = re.search(rf"{field}\s*:[^\S\n]*([^\n]*)", raw, re.I)
        return m.group(1).strip().strip('"').strip("'") if m else ""
    answer = grab("answer")
    selected = grab("selected")
    evidence = grab("evidence")
    reasoning = grab("reasoning")
    if re.fullmatch(r"(none|no|nothing|n/a)", answer.strip().strip("."), re.I):
        return {"status": "declined", "object_id": None, "selected": selected,
                "evidence": evidence, "reasoning": reasoning}
    m = re.match(r"(?:object\s*)?(\d+)\b", answer, re.I)
    if not m:
        return {"status": "failure", "object_id": None, "selected": selected,
                "evidence": evidence, "reasoning": reasoning}
    return {"status": "selected", "object_id": int(m.group(1)),
            "selected": selected, "evidence": evidence, "reasoning": reasoning}

def verify_phi2(parsed, vkb):
    if parsed["status"] != "selected":
        return None, None, []
    ids = {e["id"] for e in vkb}
    if parsed["object_id"] not in ids:
        return False, False, ["Selected object ID does not exist in the VKB."]
    entry = next(e for e in vkb if e["id"] == parsed["object_id"])
    selected_key = normalize(parsed["selected"])
    identity_record = normalize(
        entry.get("name", "") + " " + entry.get("brand_or_label", "")
    )
    identity_ok = bool(selected_key) and selected_key in identity_record
    evidence_key = normalize(parsed["evidence"])
    evidence_ok = bool(evidence_key) and evidence_key in normalize(render_entry(entry))
    notes = []
    if not identity_ok:
        notes.append("Selected identity does not match the selected object's identity fields.")
    if not evidence_ok:
        notes.append("Evidence does not occur literally in the selected object's VKB record.")
    return identity_ok, evidence_ok, notes

def run_with_phi2(vkb, vkb_text, question):
    header("SECTION 4 - QWEN VKB + PHI-2")
    print("\nFrozen VKB:\n")
    print(vkb_text or "(empty)")
    if not vkb:
        return {"status": "failure", "outcome": "empty_knowledge_base",
                "failure_reason": "The VKB is empty."}
    prompt = (
        PHI2_INSTRUCTION + vkb_text +
        f"\n\nTask: {question}\nAnswer:"
    )
    llm = get_llm()
    prompt_tokens = len(llm.tokenize(prompt.encode("utf-8")))
    budget = llm.n_ctx() - prompt_tokens - 8
    if budget < 40:
        return {"status": "failure", "outcome": "prompt_exceeds_context",
                "prompt_tokens": prompt_tokens,
                "failure_reason": "Phi-2 prompt leaves insufficient output space."}
    with quiet_c_stderr():
        out = llm(
            prompt,
            max_tokens=min(PHI2_MAX_TOKENS, budget),
            temperature=0.0,
            stop=["\n\n", "Instruct:", "Visual Knowledge Base:", "Task:"],
        )
    raw = ("Answer:" + out["choices"][0]["text"]).strip()
    print("\nPhi-2 raw output:\n")
    print(raw)
    parsed = parse_phi2(raw)
    identity_ok, evidence_ok, notes = verify_phi2(parsed, vkb)
    if parsed["status"] == "selected":
        status = "grounded_selection" if identity_ok and evidence_ok else "unverified_selection"
    elif parsed["status"] == "declined":
        status = "declined"
    else:
        status = "failure"
    return {
        "status": status,
        "outcome": parsed["status"],
        "phi2_prompt": prompt,
        "phi2_raw_output": raw,
        "prompt_tokens": prompt_tokens,
        "answer_object": parsed["object_id"],
        "selected_identity": parsed["selected"],
        "evidence": parsed["evidence"],
        "reasoning": parsed["reasoning"],
        "identity_consistent": identity_ok,
        "evidence_verified": evidence_ok,
        "verification_notes": notes,
    }

def compare(direct, without_phi2, with_phi2, vkb):
    header("SECTION 5 - COMPARISON")
    direct_label = "ANSWER RETURNED" if direct["status"] == "returned" else "NO ANSWER"
    if with_phi2["status"] == "grounded_selection":
        phi_label = "GROUNDED SELECTION"
    elif with_phi2["status"] == "unverified_selection":
        phi_label = "SELECTION RETURNED, STRUCTURALLY UNVERIFIED"
    elif with_phi2["status"] == "declined":
        phi_label = "NO OBJECT SELECTED"
    else:
        phi_label = "FAIL"
    print(f"\nQwen direct: {direct_label}")
    print("\nQwen VKB without Phi-2: NO ANSWER")
    print(f"\nQwen VKB + Phi-2: {phi_label}")
    print(f"\nFrozen VKB objects: {len(vkb)}")
    print("\nCorrectness is evaluated externally/manual; this script only checks structure.")
    return {
        "qwen_direct": direct_label,
        "qwen_without_phi2": "NO ANSWER",
        "qwen_with_phi2": phi_label,
        "shared_modular_vkb": True,
        "vkb_object_count": len(vkb),
        "correctness_requires_external_evaluation": True,
    }

def resolve_case(args):
    if args and args[0].isdigit():
        idx = int(args[0])
        if not 1 <= idx <= len(CASES):
            raise SystemExit(f"Choose a case from 1-{len(CASES)}.")
        c = CASES[idx - 1]
        return c["image"], c["question"]
    if len(args) >= 2:
        return Path(args[0]), args[1]
    if args:
        raise SystemExit('Manual usage: analyze_image_qwen.py IMAGE.png "Question"')
    for i, c in enumerate(CASES, 1):
        print(f"{i}. {c['label']} [{c['image'].name}]")
    raw = input(f"Choose 1-{len(CASES)}: ").strip()
    if not raw.isdigit() or not 1 <= int(raw) <= len(CASES):
        raise SystemExit("Invalid selection.")
    c = CASES[int(raw) - 1]
    return c["image"], c["question"]

def main():
    image_path, question = resolve_case(sys.argv[1:])
    if not image_path.exists():
        raise FileNotFoundError(image_path)

    model, processor, device = load_qwen()
    image, original_size = prepare_image(image_path)

    header("INPUT")
    print(f"\nImage: {image_path.name}")
    print(f"Original size: {original_size}")
    print(f"Qwen size: {image.size}")
    print(f'\nTask:\n"{question}"')

    # Crucial ablation rule: perception is generated once without the task.
    perception = run_perception(model, processor, device, image)
    vkb = build_vkb(perception)
    vkb_text = render_vkb(vkb)

    header("SECTION 1B - FROZEN VISUAL KNOWLEDGE BASE")
    print("\n" + (vkb_text or "(empty)"))

    direct = run_qwen_direct(model, processor, device, image, question)
    without_phi2 = run_without_phi2(vkb_text, question)
    with_phi2 = run_with_phi2(vkb, vkb_text, question)
    comparison = compare(direct, without_phi2, with_phi2, vkb)

    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    out = results_dir / f"{image_path.stem}_qwen_phi2_analysis.json"
    out.write_text(json.dumps({
        "image": str(image_path),
        "original_image_size": list(original_size),
        "qwen_image_size": list(image.size),
        "question": question,
        "experiment": {
            "perception_model": "Qwen2.5-VL-3B-Instruct",
            "reasoning_model": "Phi-2 Q4_K_M",
            "task_independent_perception": True,
            "min_pixels": MIN_PIXELS,
            "max_pixels": MAX_PIXELS,
        },
        "qwen_structured_perception": perception,
        "visual_knowledge_base": {"entries": vkb, "text": vkb_text},
        "qwen_direct": direct,
        "qwen_without_phi2": without_phi2,
        "qwen_with_phi2": with_phi2,
        "comparison": comparison,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nSaved full results to:\n{out}")

    global _LLM
    _LLM = None
    del model, processor, image
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()

if __name__ == "__main__":
    main()
