"""
Qwen2.5-VL-3B + Phi-2 modular visual reasoning experiment.

Architecture
------------
A) Qwen Direct Baseline
   Image + Task -> Qwen2.5-VL-3B -> Final answer

B) Qwen Structured Perception Without Phi-2
   Image -> Qwen2.5-VL-3B task-independent observations
         -> Frozen VKB
         -> No semantic reasoner
         -> No task-level answer

C) Proposed Modular System
   Image -> Qwen2.5-VL-3B task-independent observations
         -> Same Frozen VKB
         -> Phi-2 semantic reasoning
         -> Final selection

Important methodological rule
-----------------------------
The task/question is NEVER shown to Qwen during structured perception.

Qwen may identify visually supported object subtypes and physical features,
but it must not rank, recommend, compare, or decide task suitability.

Python only:
- parses JSON,
- formats the VKB,
- validates referenced object IDs,
- checks identity/evidence consistency.

Python does NOT:
- decide which object is cheapest,
- decide safety,
- decide suitability,
- decide edibility,
- decide allergens,
- decide expiration,
- perform semantic task reasoning.

Usage
-----
Interactive:
    python scripts/analyze_image_qwen.py

Specific predefined case:
    python scripts/analyze_image_qwen.py 3

Custom:
    python scripts/analyze_image_qwen.py path/to/image.png "Your question"

Results
-------
Saved to:
    results/<image_stem>_qwen_phi2_analysis.json
"""

import gc
import json
import os
import re
import sys
from contextlib import contextmanager
from pathlib import Path

import torch
from PIL import Image
from transformers import (
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
)


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

QWEN_DIR = ROOT / "qwen2.5-vl-3b-instruct"
PHI2_PATH = ROOT / "phi_2/phi-2.Q4_K_M.gguf"


# ============================================================
# QWEN MEMORY / GENERATION CONFIG
# ============================================================

# Memory-safe values for Apple Silicon / MPS.
MIN_PIXELS = 128 * 28 * 28
MAX_PIXELS = 512 * 28 * 28

# Extra guard before Qwen preprocessing.
MAX_IMAGE_SIDE = 1280

QWEN_OBS_TOKENS = 700
QWEN_DIRECT_TOKENS = 220


# ============================================================
# PHI-2 CONFIG
# ============================================================

PHI2_CONTEXT = 2048

# Slightly larger output room than before.
PHI2_MAX_TOKENS = 220


# ============================================================
# GENERAL
# ============================================================

MAX_FIELD_CHARS = 500
RULE = "=" * 78


# ============================================================
# TEST CASES
# ============================================================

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


# ============================================================
# FIXED TASK-INDEPENDENT QWEN PERCEPTION PROMPT
# ============================================================

OBSERVATION_PROMPT = """Inspect this image and create an object-level visual inventory.

Rules:
- Do NOT answer any user task.
- Do NOT rank, recommend, compare, or choose objects.
- Do NOT decide which object is cheapest, safest, edible, suitable, or preferred.
- Do NOT infer hidden properties or task suitability.
- Record only directly visible observations.
- List each distinct, clearly visible foreground object separately.
- Preserve important visible text as accurately as possible.
- Identify the most specific visible object subtype that the image supports.
- Describe visible physical features that may help distinguish one object from another.
- If uncertain, say so instead of guessing.

Return ONLY valid JSON in this schema:
{
  "scene_summary": "short factual description",
  "objects": [
    {
      "name": "generic object identity/type",
      "specific_type": "more specific visually supported subtype or empty string",
      "brand_or_label": "visible brand/label or empty string",
      "visible_text": "important visible text for this object or empty string",
      "visible_state": "directly visible state/condition or empty string",
      "visible_features": [
        "directly visible physical feature",
        "directly visible physical feature"
      ],
      "description": "short factual visual description",
      "uncertainty": "uncertainty or empty string"
    }
  ]
}

Do not use markdown fences."""


# ============================================================
# PHI-2 GENERIC REASONING PROMPT
# ============================================================

PHI2_INSTRUCTION = """Instruct: You are the semantic reasoning module in a visual system.

The Visual Knowledge Base below was produced before the task was shown to the
perception model.

Use only:
1. the supplied Visual Knowledge Base, and
2. ordinary commonsense semantic knowledge needed to interpret the task.

The VKB may include:
- object name
- more specific object subtype
- visible text
- visible condition/state
- visible physical features
- factual visual description
- uncertainty

Reasoning procedure:
1. Identify the constraints in the task.
2. Determine which objects can plausibly satisfy those constraints using the VKB
   and ordinary commonsense knowledge.
3. Exclude candidates that fail a required constraint.
4. If the task requires a comparison, compare the relevant visible values only
   among the remaining qualifying candidates.
5. Select none only when the available evidence is genuinely insufficient.

Do not invent visual facts absent from the VKB.
Do not assume that the numerically cheapest object automatically satisfies the task.
Do not select an object merely because one word in its name matches the task.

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

Example:

Visual Knowledge Base:
Object 1:
  name: rain boot
  visible_text: $18
  visible_state: intact

Object 2:
  name: sandal
  visible_text: $9
  visible_state: intact

Object 3:
  name: rain boot
  visible_text: $14
  visible_state: torn sole

Task: Find the lowest-priced intact item suitable for walking in heavy rain.
Answer: Object 1
Selected: rain boot
Evidence: visible_state: intact
Reasoning: Object 3 is damaged and the sandal is unsuitable for heavy rain, so Object 1 is the lowest-priced qualifying option.

Visual Knowledge Base:
"""


# ============================================================
# BASIC HELPERS
# ============================================================

def header(title):
    print("\n" + RULE)
    print(title)
    print(RULE)


def truncate(text, limit=MAX_FIELD_CHARS):
    text = str(text or "").strip()

    if len(text) <= limit:
        return text

    return text[:limit].rstrip() + " ..."


def normalize(text):
    return re.sub(
        r"[^a-z0-9]+",
        " ",
        str(text or "").lower(),
    ).strip()


@contextmanager
def quiet_c_stderr():
    """
    Suppress llama.cpp / ggml C-level logs.
    """

    saved = os.dup(2)
    devnull = os.open(os.devnull, os.O_WRONLY)

    try:
        os.dup2(devnull, 2)
        yield

    finally:
        os.dup2(saved, 2)
        os.close(devnull)
        os.close(saved)


# ============================================================
# LOAD QWEN
# ============================================================

def load_qwen():
    if not QWEN_DIR.exists():
        raise FileNotFoundError(
            f"Qwen model folder not found:\n{QWEN_DIR}"
        )

    if torch.backends.mps.is_available():
        device = "mps"
        dtype = torch.float16
    else:
        device = "cpu"
        dtype = torch.float32

    print(
        f"Loading Qwen2.5-VL-3B-Instruct "
        f"on {device} ({dtype}) ..."
    )

    model = (
        Qwen2_5_VLForConditionalGeneration
        .from_pretrained(
            QWEN_DIR,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        )
        .to(device)
    )

    model.eval()

    processor = AutoProcessor.from_pretrained(
        QWEN_DIR,
        min_pixels=MIN_PIXELS,
        max_pixels=MAX_PIXELS,
        use_fast=False,
    )

    return model, processor, device


# ============================================================
# IMAGE PREPARATION
# ============================================================

def prepare_image(image_path):
    image = Image.open(image_path).convert("RGB")

    original_size = image.size

    image.thumbnail(
        (MAX_IMAGE_SIDE, MAX_IMAGE_SIDE),
        Image.Resampling.LANCZOS,
    )

    return image, original_size


# ============================================================
# GENERIC QWEN GENERATION
# ============================================================

def qwen_generate(
    model,
    processor,
    device,
    image,
    prompt,
    max_tokens,
):
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": image,
                },
                {
                    "type": "text",
                    "text": prompt,
                },
            ],
        }
    ]

    text_prompt = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = processor(
        text=[text_prompt],
        images=[image],
        padding=True,
        return_tensors="pt",
    )

    inputs = {
        key: (
            value.to(device)
            if isinstance(value, torch.Tensor)
            else value
        )
        for key, value in inputs.items()
    }

    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=False,
            use_cache=True,
        )

    input_length = inputs["input_ids"].shape[1]

    trimmed = generated[:, input_length:]

    output = processor.batch_decode(
        trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0].strip()

    del inputs
    del generated
    del trimmed

    if device == "mps":
        torch.mps.empty_cache()

    return output


# ============================================================
# PARSE QWEN STRUCTURED OUTPUT
# ============================================================

def parse_json_output(raw):
    """
    Parse JSON only.

    No semantic repair or task reasoning is done here.
    """

    text = raw.strip()

    # Remove accidental markdown fences.
    text = re.sub(
        r"^\s*```(?:json)?\s*",
        "",
        text,
        flags=re.I,
    )

    text = re.sub(
        r"\s*```\s*$",
        "",
        text,
    )

    candidates = [text]

    # Also try the largest {...} region.
    if "{" in text and "}" in text:
        candidates.append(
            text[
                text.find("{"):
                text.rfind("}") + 1
            ]
        )

    data = None

    for candidate in candidates:
        try:
            data = json.loads(candidate)
            break

        except json.JSONDecodeError:
            continue

    if not isinstance(data, dict):
        return {
            "status": "failure",
            "scene_summary": "",
            "objects": [],
            "failure_reason": (
                "Qwen did not return parseable JSON."
            ),
        }

    raw_objects = data.get("objects")

    if not isinstance(raw_objects, list):
        return {
            "status": "failure",
            "scene_summary": truncate(
                data.get("scene_summary", "")
            ),
            "objects": [],
            "failure_reason": (
                "Qwen JSON has no valid objects list."
            ),
        }

    objects = []

    for obj in raw_objects:
        if not isinstance(obj, dict):
            continue

        features = obj.get(
            "visible_features",
            [],
        )

        if not isinstance(features, list):
            features = (
                [str(features)]
                if features
                else []
            )

        features = [
            truncate(feature)
            for feature in features
            if str(feature).strip()
        ]

        objects.append(
            {
                "name": truncate(
                    obj.get("name", "")
                ),

                "specific_type": truncate(
                    obj.get(
                        "specific_type",
                        "",
                    )
                ),

                "brand_or_label": truncate(
                    obj.get(
                        "brand_or_label",
                        "",
                    )
                ),

                "visible_text": truncate(
                    obj.get(
                        "visible_text",
                        "",
                    )
                ),

                "visible_state": truncate(
                    obj.get(
                        "visible_state",
                        "",
                    )
                ),

                "visible_features": features,

                "description": truncate(
                    obj.get(
                        "description",
                        "",
                    )
                ),

                "uncertainty": truncate(
                    obj.get(
                        "uncertainty",
                        "",
                    )
                ),
            }
        )

    return {
        "status": (
            "success"
            if objects
            else "failure"
        ),

        "scene_summary": truncate(
            data.get(
                "scene_summary",
                "",
            )
        ),

        "objects": objects,

        "failure_reason": (
            None
            if objects
            else "Qwen returned an empty object list."
        ),
    }


# ============================================================
# SECTION 1 — TASK-INDEPENDENT PERCEPTION
# ============================================================

def run_perception(
    model,
    processor,
    device,
    image,
):
    header(
        "SECTION 1 - "
        "TASK-INDEPENDENT QWEN PERCEPTION"
    )

    raw = qwen_generate(
        model,
        processor,
        device,
        image,
        OBSERVATION_PROMPT,
        QWEN_OBS_TOKENS,
    )

    print(
        "\nRaw Qwen structured perception:\n"
    )

    print(raw)

    parsed = parse_json_output(raw)

    print(
        f"\nPerception status: "
        f"{parsed['status']}"
    )

    print(
        f"Parsed objects: "
        f"{len(parsed['objects'])}"
    )

    if parsed["failure_reason"]:
        print(
            "\nFailure reason:"
        )
        print(
            parsed["failure_reason"]
        )

    parsed["prompt"] = (
        OBSERVATION_PROMPT
    )

    parsed["raw_output"] = raw

    return parsed


# ============================================================
# BUILD FROZEN VKB
# ============================================================

def build_vkb(perception):
    """
    Assign IDs only.

    No semantic filtering or ranking is done.
    """

    return [
        {
            "id": index,
            **obj,
        }

        for index, obj
        in enumerate(
            perception.get(
                "objects",
                [],
            ),
            1,
        )
    ]


def render_entry(entry):
    lines = [
        f"Object {entry['id']}:"
    ]

    for key in [
        "name",
        "specific_type",
        "brand_or_label",
        "visible_text",
        "visible_state",
    ]:
        value = entry.get(
            key,
            "",
        )

        if value:
            lines.append(
                f"  {key}: {value}"
            )

    features = entry.get(
        "visible_features",
        [],
    ) or []

    if features:
        lines.append(
            "  visible_features: "
            + "; ".join(features)
        )

    if entry.get("description"):
        lines.append(
            "  description: "
            + entry["description"]
        )

    if entry.get("uncertainty"):
        lines.append(
            "  uncertainty: "
            + entry["uncertainty"]
        )

    return "\n".join(lines)


def render_vkb(vkb):
    return "\n".join(
        render_entry(entry)
        for entry in vkb
    )


# ============================================================
# SECTION 2 — QWEN DIRECT BASELINE
# ============================================================

def run_qwen_direct(
    model,
    processor,
    device,
    image,
    question,
):
    header(
        "SECTION 2 - "
        "QWEN DIRECT BASELINE"
    )

    prompt = (
        "Answer the visual task directly and concisely. "
        "State the selected object and visible evidence "
        "supporting the answer.\n\n"
        f"Task: {question}"
    )

    raw = qwen_generate(
        model,
        processor,
        device,
        image,
        prompt,
        QWEN_DIRECT_TOKENS,
    )

    print(
        "\nQwen direct output:\n"
    )

    print(
        raw
        if raw
        else "(empty)"
    )

    return {
        "prompt": prompt,

        "raw_output": raw,

        "status": (
            "returned"
            if raw
            else "failure"
        ),

        "note": (
            "Correctness is not decided "
            "by this inference script."
        ),
    }


# ============================================================
# SECTION 3 — WITHOUT PHI-2
# ============================================================

def run_without_phi2(
    vkb_text,
    question,
):
    header(
        "SECTION 3 - "
        "QWEN VKB WITHOUT PHI-2"
    )

    print(
        "\nFrozen VKB:\n"
    )

    print(
        vkb_text
        if vkb_text
        else "(empty)"
    )

    print(
        f'\nTask:\n"{question}"'
    )

    print(
        "\nResult: "
        "NO TASK-LEVEL ANSWER"
    )

    reason = (
        "The semantic reasoning module is disabled. "
        "Python does not interpret the task or select "
        "an object as a rule-based substitute."
    )

    print(
        "\nReason:"
    )

    print(reason)

    return {
        "visual_kb": vkb_text,

        "phi2_enabled": False,

        "answer": None,

        "status": "failure",

        "outcome": (
            "no_semantic_reasoner"
        ),

        "failure_reason": reason,
    }


# ============================================================
# LOAD PHI-2
# ============================================================

_LLM = None


def get_llm():
    global _LLM

    if _LLM is None:
        if not PHI2_PATH.exists():
            raise FileNotFoundError(
                f"Phi-2 model not found:\n"
                f"{PHI2_PATH}"
            )

        from llama_cpp import Llama

        with quiet_c_stderr():
            _LLM = Llama(
                model_path=str(
                    PHI2_PATH
                ),
                n_ctx=PHI2_CONTEXT,
                verbose=False,
            )

    return _LLM


# ============================================================
# PARSE PHI-2 OUTPUT
# ============================================================

def parse_phi2(raw):
    """
    Parse only the four requested fields.
    """

    def grab(field):
        match = re.search(
            rf"{field}\s*:"
            rf"[^\S\n]*"
            rf"([^\n]*)",
            raw,
            flags=re.I,
        )

        if not match:
            return ""

        return (
            match
            .group(1)
            .strip()
            .strip('"')
            .strip("'")
        )

    answer = grab("answer")
    selected = grab("selected")
    evidence = grab("evidence")
    reasoning = grab("reasoning")

    if re.fullmatch(
        r"(none|no|nothing|n/a)",
        answer.strip().strip("."),
        flags=re.I,
    ):
        return {
            "status": "declined",
            "object_id": None,
            "selected": selected,
            "evidence": evidence,
            "reasoning": reasoning,
        }

    match = re.match(
        r"(?:object\s*)?"
        r"(\d+)\b",
        answer,
        flags=re.I,
    )

    if not match:
        return {
            "status": "failure",
            "object_id": None,
            "selected": selected,
            "evidence": evidence,
            "reasoning": reasoning,
        }

    return {
        "status": "selected",

        "object_id": int(
            match.group(1)
        ),

        "selected": selected,

        "evidence": evidence,

        "reasoning": reasoning,
    }


# ============================================================
# STRUCTURAL VALIDATION
# ============================================================

def identity_candidates(
    selected_text,
    vkb,
):
    """
    Literal identity matching only.

    This does not evaluate whether the selected
    object actually satisfies the user's task.
    """

    selected_key = normalize(
        selected_text
    )

    if not selected_key:
        return []

    matches = []

    for entry in vkb:
        identity_record = normalize(
            " ".join(
                [
                    entry.get(
                        "name",
                        "",
                    ),

                    entry.get(
                        "specific_type",
                        "",
                    ),

                    entry.get(
                        "brand_or_label",
                        "",
                    ),
                ]
            )
        )

        if (
            selected_key
            and selected_key
            in identity_record
        ):
            matches.append(
                entry["id"]
            )

    return matches


def verify_phi2(
    parsed,
    vkb,
):
    """
    Check only:
    - object ID exists,
    - selected identity matches that object,
    - evidence is literally present in that record.

    This does NOT check semantic correctness.
    """

    if parsed["status"] != "selected":
        return (
            None,
            None,
            [],
        )

    valid_ids = {
        entry["id"]
        for entry in vkb
    }

    if (
        parsed["object_id"]
        not in valid_ids
    ):
        return (
            False,
            False,
            [
                "Selected object ID "
                "does not exist in the VKB."
            ],
        )

    entry = next(
        entry
        for entry in vkb
        if entry["id"]
        == parsed["object_id"]
    )

    notes = []

    # ----------------------------
    # Identity consistency
    # ----------------------------

    selected = (
        parsed.get(
            "selected",
            "",
        )
        or ""
    )

    matches = identity_candidates(
        selected,
        vkb,
    )

    identity_ok = (
        matches
        == [entry["id"]]
    )

    if not identity_ok:
        notes.append(
            "Selected identity does not uniquely "
            "match the selected object's identity "
            f"fields. Matches: {matches}"
        )

    # ----------------------------
    # Evidence consistency
    # ----------------------------

    evidence_key = normalize(
        parsed.get(
            "evidence",
            "",
        )
    )

    record_key = normalize(
        render_entry(entry)
    )

    evidence_ok = (
        bool(evidence_key)
        and evidence_key
        in record_key
    )

    if not evidence_ok:
        notes.append(
            "Evidence does not occur literally "
            "in the selected object's VKB record."
        )

    return (
        identity_ok,
        evidence_ok,
        notes,
    )


# ============================================================
# SECTION 4 — QWEN VKB + PHI-2
# ============================================================

def run_with_phi2(
    vkb,
    vkb_text,
    question,
):
    header(
        "SECTION 4 - "
        "QWEN VKB + PHI-2"
    )

    print(
        "\nFrozen VKB:\n"
    )

    print(
        vkb_text
        if vkb_text
        else "(empty)"
    )

    print(
        f'\nTask:\n"{question}"'
    )

    if not vkb:
        reason = (
            "The VKB is empty."
        )

        print(
            "\nResult: FAIL"
        )

        print(reason)

        return {
            "status": "failure",

            "outcome": (
                "empty_knowledge_base"
            ),

            "failure_reason": reason,
        }

    prompt = (
        PHI2_INSTRUCTION
        + vkb_text
        + f"\n\nTask: {question}"
        + "\nAnswer:"
    )

    llm = get_llm()

    prompt_tokens = len(
        llm.tokenize(
            prompt.encode(
                "utf-8"
            )
        )
    )

    budget = (
        llm.n_ctx()
        - prompt_tokens
        - 8
    )

    print(
        f"\nPhi-2 prompt tokens: "
        f"{prompt_tokens}"
    )

    print(
        f"Phi-2 context size: "
        f"{llm.n_ctx()}"
    )

    if budget < 40:
        reason = (
            "Phi-2 prompt leaves "
            "insufficient output space."
        )

        print(
            "\nResult: FAIL"
        )

        print(reason)

        return {
            "status": "failure",

            "outcome": (
                "prompt_exceeds_context"
            ),

            "prompt_tokens": (
                prompt_tokens
            ),

            "failure_reason": reason,
        }

    with quiet_c_stderr():
        output = llm(
            prompt,

            max_tokens=min(
                PHI2_MAX_TOKENS,
                budget,
            ),

            temperature=0.0,

            stop=[
                "\n\n",
                "Instruct:",
                "Visual Knowledge Base:",
                "Task:",
            ],
        )

    raw = (
        "Answer:"
        + output[
            "choices"
        ][0]["text"]
    ).strip()

    print(
        "\nPhi-2 raw output:\n"
    )

    print(raw)

    parsed = parse_phi2(raw)

    (
        identity_ok,
        evidence_ok,
        notes,
    ) = verify_phi2(
        parsed,
        vkb,
    )

    if (
        parsed["status"]
        == "selected"
    ):
        if (
            identity_ok
            and evidence_ok
        ):
            status = (
                "grounded_selection"
            )

        else:
            status = (
                "unverified_selection"
            )

    elif (
        parsed["status"]
        == "declined"
    ):
        status = "declined"

    else:
        status = "failure"

    result = {
        "status": status,

        "outcome": (
            parsed["status"]
        ),

        "phi2_prompt": prompt,

        "phi2_raw_output": raw,

        "prompt_tokens": (
            prompt_tokens
        ),

        "answer_object": (
            parsed["object_id"]
        ),

        "selected_identity": (
            parsed["selected"]
        ),

        "evidence": (
            parsed["evidence"]
        ),

        "reasoning": (
            parsed["reasoning"]
        ),

        "identity_consistent": (
            identity_ok
        ),

        "evidence_verified": (
            evidence_ok
        ),

        "verification_notes": notes,
    }

    # ----------------------------
    # Console summary
    # ----------------------------

    if (
        parsed["status"]
        == "selected"
    ):
        print(
            "\nSelected object: "
            f"Object "
            f"{parsed['object_id']}"
        )

        print(
            "Selected identity: "
            f"{parsed['selected']}"
        )

        print(
            "Evidence: "
            f"{parsed['evidence']}"
        )

        print(
            "Reasoning: "
            f"{parsed['reasoning']}"
        )

        print(
            "Identity consistent: "
            f"{identity_ok}"
        )

        print(
            "Evidence verified: "
            f"{evidence_ok}"
        )

        if notes:
            print(
                "\nStructural "
                "validation notes:"
            )

            for note in notes:
                print(
                    f"  - {note}"
                )

    elif (
        parsed["status"]
        == "declined"
    ):
        print(
            "\nResult: "
            "NO OBJECT SELECTED"
        )

        print(
            "Reasoning: "
            + (
                parsed["reasoning"]
                or "(none)"
            )
        )

    else:
        print(
            "\nResult: "
            "PHI-2 OUTPUT COULD "
            "NOT BE PARSED"
        )

    return result


# ============================================================
# SECTION 5 — COMPARISON
# ============================================================

def compare(
    direct,
    without_phi2,
    with_phi2,
    vkb,
):
    header(
        "SECTION 5 - COMPARISON"
    )

    direct_label = (
        "ANSWER RETURNED"
        if direct["status"]
        == "returned"
        else "NO ANSWER"
    )

    without_label = (
        "NO ANSWER"
    )

    if (
        with_phi2["status"]
        == "grounded_selection"
    ):
        phi_label = (
            "GROUNDED SELECTION"
        )

    elif (
        with_phi2["status"]
        == "unverified_selection"
    ):
        phi_label = (
            "SELECTION RETURNED, "
            "STRUCTURALLY UNVERIFIED"
        )

    elif (
        with_phi2["status"]
        == "declined"
    ):
        phi_label = (
            "NO OBJECT SELECTED"
        )

    else:
        phi_label = "FAIL"

    print(
        f"\nQwen direct: "
        f"{direct_label}"
    )

    print(
        "\nQwen VKB without Phi-2: "
        f"{without_label}"
    )

    print(
        "\nQwen VKB + Phi-2: "
        f"{phi_label}"
    )

    print(
        f"\nFrozen VKB objects: "
        f"{len(vkb)}"
    )

    print(
        "\nCorrectness is evaluated "
        "externally/manual. "
        "This script only checks "
        "structural grounding."
    )

    return {
        "qwen_direct": (
            direct_label
        ),

        "qwen_without_phi2": (
            without_label
        ),

        "qwen_with_phi2": (
            phi_label
        ),

        "shared_modular_vkb": True,

        "vkb_object_count": (
            len(vkb)
        ),

        "correctness_requires_external_evaluation": (
            True
        ),
    }


# ============================================================
# CLI
# ============================================================

def resolve_case(args):
    # ----------------------------------------
    # Predefined case number
    # ----------------------------------------

    if args and args[0].isdigit():
        index = int(args[0])

        if not (
            1
            <= index
            <= len(CASES)
        ):
            raise SystemExit(
                f"Choose a case "
                f"from 1-{len(CASES)}."
            )

        case = CASES[
            index - 1
        ]

        return (
            case["image"],
            case["question"],
        )

    # ----------------------------------------
    # Custom image + question
    # ----------------------------------------

    if len(args) >= 2:
        return (
            Path(args[0]),
            args[1],
        )

    if args:
        raise SystemExit(
            "Manual usage:\n"
            'python scripts/'
            'analyze_image_qwen.py '
            'IMAGE.png "Question"'
        )

    # ----------------------------------------
    # Interactive mode
    # ----------------------------------------

    for i, case in enumerate(
        CASES,
        1,
    ):
        print(
            f"{i}. "
            f"{case['label']} "
            f"[{case['image'].name}]"
        )

    raw = input(
        f"Choose 1-{len(CASES)}: "
    ).strip()

    if (
        not raw.isdigit()
        or not (
            1
            <= int(raw)
            <= len(CASES)
        )
    ):
        raise SystemExit(
            "Invalid selection."
        )

    case = CASES[
        int(raw) - 1
    ]

    return (
        case["image"],
        case["question"],
    )


# ============================================================
# MAIN
# ============================================================

def main():
    image_path, question = (
        resolve_case(
            sys.argv[1:]
        )
    )

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found:\n"
            f"{image_path}"
        )

    # ----------------------------------------
    # Load Qwen once
    # ----------------------------------------

    model, processor, device = (
        load_qwen()
    )

    # ----------------------------------------
    # Prepare image once
    # ----------------------------------------

    image, original_size = (
        prepare_image(
            image_path
        )
    )

    header("INPUT")

    print(
        f"\nImage: "
        f"{image_path.name}"
    )

    print(
        f"Original size: "
        f"{original_size}"
    )

    print(
        f"Qwen size: "
        f"{image.size}"
    )

    print(
        f'\nTask:\n"{question}"'
    )

    # ========================================================
    # SECTION 1
    #
    # The task is NOT passed here.
    # ========================================================

    perception = (
        run_perception(
            model,
            processor,
            device,
            image,
        )
    )

    # ========================================================
    # BUILD + FREEZE VKB
    # ========================================================

    vkb = build_vkb(
        perception
    )

    vkb_text = render_vkb(
        vkb
    )

    header(
        "SECTION 1B - "
        "FROZEN VISUAL "
        "KNOWLEDGE BASE"
    )

    print(
        "\n"
        + (
            vkb_text
            if vkb_text
            else "(empty)"
        )
    )

    # ========================================================
    # SECTION 2 — QWEN DIRECT
    # ========================================================

    direct = run_qwen_direct(
        model,
        processor,
        device,
        image,
        question,
    )

    # ========================================================
    # SECTION 3 — NO PHI-2
    # ========================================================

    without_phi2 = (
        run_without_phi2(
            vkb_text,
            question,
        )
    )

    # ========================================================
    # SECTION 4 — WITH PHI-2
    # ========================================================

    with_phi2 = run_with_phi2(
        vkb,
        vkb_text,
        question,
    )

    # ========================================================
    # SECTION 5 — COMPARISON
    # ========================================================

    comparison = compare(
        direct,
        without_phi2,
        with_phi2,
        vkb,
    )

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    results_dir = (
        ROOT / "results"
    )

    results_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        results_dir
        / (
            image_path.stem
            + "_qwen_phi2_analysis.json"
        )
    )

    payload = {
        "image": str(
            image_path
        ),

        "original_image_size": list(
            original_size
        ),

        "qwen_image_size": list(
            image.size
        ),

        "question": question,

        "experiment": {
            "perception_model": (
                "Qwen2.5-VL-3B-Instruct"
            ),

            "reasoning_model": (
                "Phi-2 Q4_K_M"
            ),

            "architecture": (
                "Qwen structured perception "
                "-> frozen VKB -> Phi-2"
            ),

            "task_independent_perception": (
                True
            ),

            "qwen_min_pixels": (
                MIN_PIXELS
            ),

            "qwen_max_pixels": (
                MAX_PIXELS
            ),

            "max_image_side": (
                MAX_IMAGE_SIDE
            ),

            "phi2_context": (
                PHI2_CONTEXT
            ),

            "phi2_max_tokens": (
                PHI2_MAX_TOKENS
            ),
        },

        "qwen_structured_perception": (
            perception
        ),

        "visual_knowledge_base": {
            "entries": vkb,
            "text": vkb_text,
        },

        "qwen_direct": direct,

        "qwen_without_phi2": (
            without_phi2
        ),

        "qwen_with_phi2": (
            with_phi2
        ),

        "comparison": (
            comparison
        ),
    }

    output_path.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(
        "\nSaved full results to:\n"
        f"{output_path}"
    )

    # ========================================================
    # CLEANUP
    # ========================================================

    global _LLM

    _LLM = None

    del model
    del processor
    del image

    gc.collect()

    if device == "mps":
        torch.mps.empty_cache()


if __name__ == "__main__":
    main()
