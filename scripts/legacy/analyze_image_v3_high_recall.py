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
      -> multi-source proposal pool      -> the SAME raw perception
      -> generic object consolidation   -> the SAME consolidation
      -> Visual Knowledge Base          -> the SAME Visual Knowledge Base
      -> (no reasoning module)          -> Phi-2 semantic reasoning
      -> answer or honest failure       -> answer or honest failure

PROPOSAL RECALL
---------------
Object identity is never taken from <OD> alone. <OD> routinely returns one
region for a scene holding several objects, and consolidation cannot recover
an object that no source ever proposed. So the pool is filled from every
Florence signal that emits regions -- <OD>, <DENSE_REGION_CAPTION>,
<REGION_PROPOSAL>, and grounding of phrases discovered in Florence's own scene
captions (<CAPTION_TO_PHRASE_GROUNDING> for whole captions,
<OPEN_VOCABULARY_DETECTION> for single phrases). Phrases are extracted by a
vocabulary-free heuristic, so no object name is ever written into this file.
No second detector and no second VLM is introduced, and Phi-2 is never used
for perception.

Section 2 keeps a third, weaker baseline: the complex question handed
straight to Florence-2-base with no task token and no knowledge base.

PERCEPTION vs REASONING
-----------------------
Raw Florence output is never edited. It is recorded verbatim, then a separate
consolidation stage derives an object-centric knowledge base from it. That
stage runs BEFORE the question is read and never sees it: the same image
yields the same knowledge base for every task. It may reason about duplicate
regions, containment, overlap, parent/child regions, and which text or
caption belongs to which region. It may NOT reason about what an object is
for, whether it is safe, edible, suitable, or wanted. Those are semantic
judgements and belong to Phi-2 alone.

Every consolidation decision is made from domain-independent evidence -- box
area, IoU, intersection-over-smaller, containment, how many independent
Florence signals proposed a region, token overlap between two Florence
strings, and span-to-region distance. There is no category list, no keyword
table, and no rule that names any object type.

Ground rules enforced by this file:
  * Python never performs semantic reasoning. It parses model output, formats
    the knowledge base, and checks that a selected object ID really exists and
    that the quoted evidence really appears in that object's record. It never
    decides what is edible, drinkable, safe, or suitable.
  * No bounding-box reasoning. Boxes are used only for cropping, overlap,
    containment, region association, and deduplication. They are dropped from
    the knowledge base, from both pipelines, and from every answer. No
    distances, no leftmost/rightmost, no geometry in any task decision.
  * Nothing is repaired, cherry-picked, or hard-coded. Failures print as
    failures; raw model output is preserved in the saved JSON.

Results go to results/<image_stem>_full_analysis.json.
See results/BASELINE_FAILURE.md for the whole-image <OCR> failure that
motivated the per-region consensus extraction used here.
"""
import json
import math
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

# A short Florence <CAPTION> per candidate region. Perception only, identical
# for both pipelines. Set False to reduce Section 1 runtime -- regions whose
# OCR is empty then carry only their detection label and region description.
INCLUDE_CROP_CAPTION = True

# --- Proposal generation. More sources means higher region recall; every one
# of them is a Florence-2 task, and all of them are noisy.
MAX_GROUNDING_PHRASES = 12     # caption-derived phrases grounded per image
MAX_PHRASE_TOKENS = 3          # a discovered phrase is at most this many words
MAX_BOXES_PER_PHRASE = 6       # one phrase may legitimately ground several regions
MAX_CANDIDATE_REGIONS = 40     # cost ceiling on per-region perception
SEED_DEDUP_IOU = 0.85          # pre-evidence dedup: identical boxes, identical crops

# --- Consolidation thresholds. Geometric/lexical only; no category knowledge.
IOU_DUPLICATE = 0.55           # two proposals describe one region
DUP_CONTAINMENT = 0.90         # ... or one sits almost entirely inside the other
DUP_AREA_RATIO = 0.70          # ... at nearly the same size
CONTEXT_AREA_FRACTION = 0.35   # a region this large that overlaps smaller ones
CONTEXT_OVERLAP_IOS = 0.25     # ... by at least this much
CONTEXT_CHILD_AREA_RATIO = 0.50  # ... where the other is at most half its size
NEST_CONTAINMENT = 0.75        # below this a region is not a nesting candidate
NEST_AMBIGUOUS_FLOOR = 0.50    # 0.50-0.75 is recorded as unresolved overlap
NEST_MAX_AREA_RATIO = 0.80     # a near-equal-size region is not a child
NEST_TINY_AREA_RATIO = 0.15    # a very small region is more likely a sub-part
NEST_MINUTE_AREA_RATIO = 0.05  # ... and a minute one more likely still
NEST_DECISION_MARGIN = 2       # below this the nesting call stays ambiguous
MERGE_MIN_IOS = 0.50           # evidence-based merge needs real overlap ...
MERGE_MIN_OCR_SIM = 0.60       # ... plus near-identical text evidence
MERGE_MIN_CAPTION_SIM = 0.80   # ... or near-identical crop descriptions
MERGE_MIN_TOKENS = 3           # too little text to compare is not evidence
SPAN_ATTACH_CONTAINMENT = 0.50  # a text span this far inside a region is its text
SPAN_ATTACH_DIST_FRAC = 0.03   # ... else attach to a single region this close
MIN_ECHO_CHUNK = 4             # question-echo detector (Section 2)
MAX_ECHO_CHUNKS = 6
MAX_FIELD_CHARS = 300          # keeps the Phi-2 prompt inside phi-2's context
MAX_RENDERED_CONFLICTS = 3     # the rest stay in the JSON audit log
MAX_RENDERED_PHRASES = 3       # ... likewise for grounded phrases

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

# Scene-level captions. Recorded as raw perception for auditing; no pipeline
# consumes them, because the knowledge base is object-centric.
WHOLE_IMAGE_TASKS = [
    ("<CAPTION>", "Short caption"),
    ("<DETAILED_CAPTION>", "Detailed caption"),
    ("<MORE_DETAILED_CAPTION>", "Most detailed caption"),
]

# Function words and image-description filler only. Deliberately contains no
# object noun of any kind -- adding one would make consolidation
# domain-specific.
STOPWORDS = {
    "the", "a", "an", "of", "on", "in", "at", "to", "for", "from", "by", "with",
    "and", "or", "but", "is", "are", "was", "were", "be", "been", "it", "its",
    "this", "that", "these", "those", "there", "here", "as", "into", "onto",
    "over", "under", "up", "down", "out", "off", "top", "next", "some", "several",
    "other", "another", "each", "all", "both", "one", "two", "three", "four",
    "five", "six", "seven", "eight", "nine", "ten", "image", "photo", "picture",
    "photograph", "shows", "showing", "shown", "sitting", "standing", "lying",
    "placed", "close", "view", "front", "back", "background", "foreground",
    "side", "left", "right", "middle", "center", "centre", "group", "pair",
    "set", "row", "line", "my", "me", "i", "you", "your", "we", "us",
    # Generic English description filler that would otherwise be glued onto a
    # discovered phrase. Still no object noun of any kind.
    "including", "includes", "include", "containing", "contains", "contain",
    "different", "various", "variety", "type", "types", "kind", "kinds",
    "appears", "appear", "seems", "seem", "arranged", "neatly", "along",
    "also", "made", "used", "using", "has", "have", "had", "can", "very",
    "slightly", "blurred", "blurry", "focus", "giving", "written", "reads",
}

# Common English words that end in "-est" without being superlatives. Used only
# to keep the comparative-task test from firing on them; it is a language-level
# list, and contains no object or domain word.
NON_SUPERLATIVE_EST = {
    "suggest", "request", "protest", "contest", "arrest", "invest", "digest",
    "ingest", "harvest", "honest", "forest", "guest", "quest", "manifest",
    "interest", "priest", "modest", "earnest", "rest", "test", "nest", "chest",
}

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


def run_task(model, processor, device, image, task_token, extra_kwargs=None,
             max_new_tokens=512, text_input=""):
    """`text_input` is appended for the Florence tasks that take one, e.g.
    <CAPTION_TO_PHRASE_GROUNDING> or <OPEN_VOCABULARY_DETECTION>; the processor
    substitutes it into that task's prompt template."""
    inputs = processor(text=task_token + text_input, images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        generated_ids = model.generate(
            input_ids=inputs["input_ids"], pixel_values=inputs["pixel_values"],
            max_new_tokens=max_new_tokens, num_beams=3, do_sample=False,
            **(extra_kwargs or {}),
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
# GENERIC GEOMETRY. Used for cropping, overlap, containment, region
# association and deduplication only -- never for a task decision, and never
# exposed to either pipeline.
# ---------------------------------------------------------------------------

def box_area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def intersect_area(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def iou(a, b):
    union = box_area(a) + box_area(b) - intersect_area(a, b)
    return intersect_area(a, b) / union if union > 0 else 0.0


def containment(inner, outer):
    """Fraction of `inner` that lies inside `outer`."""
    area = box_area(inner)
    return intersect_area(inner, outer) / area if area > 0 else 0.0


def intersection_over_smaller(a, b):
    smaller = min(box_area(a), box_area(b))
    return intersect_area(a, b) / smaller if smaller > 0 else 0.0


def union_box(a, b):
    return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]


def clip_box(b, image_size):
    w, h = image_size
    return [max(0.0, min(float(b[0]), w)), max(0.0, min(float(b[1]), h)),
            max(0.0, min(float(b[2]), w)), max(0.0, min(float(b[3]), h))]


def box_gap(a, b):
    """Euclidean gap between two boxes; 0 when they touch or overlap."""
    dx = max(a[0] - b[2], b[0] - a[2], 0.0)
    dy = max(a[1] - b[3], b[1] - a[3], 0.0)
    return math.hypot(dx, dy)


def quad_to_box(quad):
    xs, ys = quad[0::2], quad[1::2]
    return [min(xs), min(ys), max(xs), max(ys)]


# ---------------------------------------------------------------------------
# GENERIC TEXT COMPARISON. String handling only: these functions never decide
# what a word means, only whether two Florence strings share vocabulary.
# ---------------------------------------------------------------------------

def normalize(text):
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def compact(text):
    return re.sub(r"[^a-z0-9]+", "", (text or "").lower())


def content_tokens(text):
    return [t for t in normalize(text).split() if len(t) >= 3 and t not in STOPWORDS]


def token_match(a, b):
    """Same token, or a shared 6-character stem so that a singular and a plural
    of the same string ("cylinder"/"cylinders") count as one term. Six
    characters, not five, so that short unrelated words do not collide."""
    if a == b:
        return True
    return len(a) >= 6 and len(b) >= 6 and a[:6] == b[:6]


def shares_term(tokens_a, tokens_b):
    return any(token_match(x, y) for x in tokens_a for y in tokens_b)


def jaccard(tokens_a, tokens_b):
    set_a, set_b = set(tokens_a), set(tokens_b)
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def truncate(text, limit=MAX_FIELD_CHARS):
    text = (text or "").strip()
    return text if len(text) <= limit else text[:limit].rstrip() + " ..."


class DisjointSet:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, i, j):
        ri, rj = self.find(i), self.find(j)
        if ri != rj:
            self.parent[max(ri, rj)] = min(ri, rj)

    def groups(self, n):
        buckets = {}
        for i in range(n):
            buckets.setdefault(self.find(i), []).append(i)
        return [buckets[k] for k in sorted(buckets)]


# ---------------------------------------------------------------------------
# STAGE 1 -- RAW FLORENCE PERCEPTION. Recorded verbatim and never modified.
# ---------------------------------------------------------------------------

def task_supported(processor, task_token):
    """Ask the installed processor whether it knows this task, rather than
    assuming a Florence build. Unsupported tasks are reported, never faked."""
    without = getattr(processor, "task_prompts_without_inputs", {})
    with_input = getattr(processor, "task_prompts_with_input", {})
    return task_token in without or task_token in with_input


def discover_phrases(captions):
    """Candidate object phrases from Florence's own scene captions.

    Deliberately dumb and vocabulary-free: split on non-alphanumerics, break
    the stream at function words and very short tokens, and keep the trailing
    words of each surviving run. It has no idea what any of these phrases mean
    and contains no list of object names -- whatever Florence wrote is what
    gets grounded."""
    phrases = []
    for caption in captions:
        # Punctuation first: a caption listing several objects separates them
        # with commas, and running the whole sentence through one tokeniser
        # would glue neighbouring list items into a single phrase.
        for clause in re.split(r"[.,;:!?()\[\]\"']+", (caption or "").lower()):
            run = []
            for token in re.split(r"[^a-z0-9]+", clause):
                if not token or token in STOPWORDS or len(token) < 3:
                    if run:
                        phrases.append(" ".join(run[-MAX_PHRASE_TOKENS:]))
                        run = []
                else:
                    run.append(token)
            if run:
                phrases.append(" ".join(run[-MAX_PHRASE_TOKENS:]))
    seen, unique = set(), []
    for phrase in phrases:
        key = normalize(phrase)
        if key and key not in seen:
            seen.add(key)
            unique.append(phrase)
    return unique[:MAX_GROUNDING_PHRASES]


def run_scene_perception(model, processor, device, image):
    """Every Florence signal that can propose a region, plus the scene captions
    that seed phrase discovery. Each source is recorded separately and raw."""
    scene = {}
    for task_token, _label in WHOLE_IMAGE_TASKS:
        scene[task_token], _ = run_task(model, processor, device, image, task_token)

    od, _ = run_task(model, processor, device, image, "<OD>")
    dense, _ = run_task(model, processor, device, image, "<DENSE_REGION_CAPTION>")

    region_proposal, region_proposal_note = {"bboxes": [], "labels": []}, None
    if task_supported(processor, "<REGION_PROPOSAL>"):
        try:
            region_proposal, _ = run_task(model, processor, device, image, "<REGION_PROPOSAL>")
        except Exception as exc:  # noqa: BLE001 -- report, never fabricate
            region_proposal_note = f"<REGION_PROPOSAL> failed on this installation: {exc}"
    else:
        region_proposal_note = "REGION_PROPOSAL unsupported by this Florence installation"

    captions = [scene[t] for t, _ in WHOLE_IMAGE_TASKS if isinstance(scene[t], str)]
    phrases = discover_phrases(captions)

    caption_grounding, phrase_grounding, grounding_note = [], [], None
    if task_supported(processor, "<CAPTION_TO_PHRASE_GROUNDING>"):
        # Whole captions go to the task whose prompt is written for captions.
        for caption in captions:
            try:
                result, _ = run_task(model, processor, device, image,
                                     "<CAPTION_TO_PHRASE_GROUNDING>", text_input=caption)
            except Exception as exc:  # noqa: BLE001
                grounding_note = f"<CAPTION_TO_PHRASE_GROUNDING> failed: {exc}"
                break
            caption_grounding.append({"caption": caption, "result": result})
    else:
        grounding_note = "CAPTION_TO_PHRASE_GROUNDING unsupported by this Florence installation"

    if task_supported(processor, "<OPEN_VOCABULARY_DETECTION>"):
        # Single discovered phrases go to the task whose prompt is written for
        # one phrase; it also returns several instances of a repeated object.
        for phrase in phrases:
            try:
                result, _ = run_task(model, processor, device, image,
                                     "<OPEN_VOCABULARY_DETECTION>", text_input=phrase)
            except Exception as exc:  # noqa: BLE001
                grounding_note = f"<OPEN_VOCABULARY_DETECTION> failed: {exc}"
                break
            phrase_grounding.append({"phrase": phrase, "result": result})
    elif grounding_note is None:
        grounding_note = "OPEN_VOCABULARY_DETECTION unsupported by this Florence installation"

    return {
        "whole_image_tasks": scene,
        "od": od,
        "dense_region_caption": dense,
        "region_proposal": region_proposal,
        "region_proposal_note": region_proposal_note,
        "discovered_phrases": phrases,
        "caption_grounding": caption_grounding,
        "phrase_grounding": phrase_grounding,
        "grounding_note": grounding_note,
    }


def ocr_region_consensus(model, processor, device, image, box):
    """Read text off one region, twice, under independent sampling seeds, and
    keep only the spans both runs agree on. Returns the surviving spans with
    their boxes mapped back into image coordinates, plus both raw runs.

    Nothing is dropped for being empty: absence of text is itself evidence."""
    w, h = image.size
    cx1 = int(max(0, box[0] - CROP_PADDING))
    cy1 = int(max(0, box[1] - CROP_PADDING))
    cx2 = int(min(w, box[2] + CROP_PADDING))
    cy2 = int(min(h, box[3] + CROP_PADDING))
    if cx2 <= cx1 or cy2 <= cy1:
        return [], []
    crop = image.crop((cx1, cy1, cx2, cy2))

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
        )["<OCR_WITH_REGION>"]
        runs.append({"seed": seed, "labels": list(parsed.get("labels", [])),
                     "quad_boxes": [list(q) for q in parsed.get("quad_boxes", [])]})

    agreed = {normalize(s.replace("</s>", "")) for s in runs[1]["labels"]}
    spans = []
    for label, quad in zip(runs[0]["labels"], runs[0]["quad_boxes"]):
        text = label.replace("</s>", "").strip()
        key = normalize(text)
        if not key or key not in agreed:
            continue
        b = quad_to_box(quad)
        spans.append({
            "text": text,
            "box": [b[0] + cx1, b[1] + cy1, b[2] + cx1, b[3] + cy1],
            "source": "region_ocr_consensus",
        })
    return spans, runs


def caption_region(model, processor, device, image, box):
    w, h = image.size
    cx1 = int(max(0, box[0] - CROP_PADDING))
    cy1 = int(max(0, box[1] - CROP_PADDING))
    cx2 = int(min(w, box[2] + CROP_PADDING))
    cy2 = int(min(h, box[3] + CROP_PADDING))
    if cx2 <= cx1 or cy2 <= cy1:
        return ""
    crop = image.crop((cx1, cy1, cx2, cy2))
    caption, _ = run_task(model, processor, device, crop, "<CAPTION>", max_new_tokens=64)
    return caption.strip() if isinstance(caption, str) else ""


# ---------------------------------------------------------------------------
# STAGE 2 -- GENERIC OBJECT CONSOLIDATION.
#
# Runs before the question is read and never receives it. Perception cleaning
# only: duplicates, containment, overlap, parent/child regions, which text
# belongs to which region, and where Florence contradicts itself. No rule here
# refers to any object category, and no rule asks what an object is for.
# ---------------------------------------------------------------------------

def collect_proposals(perception, image_size):
    """One pool from every region-emitting Florence signal. Object identity is
    never taken from <OD> alone: a region that only phrase grounding found is
    as admissible a proposal as one <OD> returned, and each keeps a reference
    back to the raw output it came from.

    Nothing is merged here -- this is only the pool."""
    proposals = []

    def add(signal, label, box, reference):
        proposals.append({
            "proposal_id": len(proposals) + 1,
            "signal": signal,
            "index": sum(1 for p in proposals if p["signal"] == signal) + 1,
            "label": (label or "").strip(),
            "box": clip_box(box, image_size),
            "raw_output_reference": reference,
        })

    od = perception["od"]
    for i, (box, label) in enumerate(zip(od.get("bboxes", []), od.get("labels", []))):
        add("od", label, box, {"task": "<OD>", "index": i})

    dense = perception["dense_region_caption"]
    for i, (box, label) in enumerate(zip(dense.get("bboxes", []), dense.get("labels", []))):
        add("dense_region_caption", label, box, {"task": "<DENSE_REGION_CAPTION>", "index": i})

    proposal = perception["region_proposal"]
    for i, box in enumerate(proposal.get("bboxes", [])):
        labels = proposal.get("labels", [])
        # <REGION_PROPOSAL> is deliberately unlabelled; the crop caption run
        # later is what describes it. An unlabelled region is still a region.
        add("region_proposal", labels[i] if i < len(labels) else "",
            box, {"task": "<REGION_PROPOSAL>", "index": i})

    for g, entry in enumerate(perception["caption_grounding"]):
        result = entry["result"]
        pairs = list(zip(result.get("bboxes", []), result.get("labels", [])))
        for i, (box, label) in enumerate(pairs):
            add("phrase_grounding", label, box,
                {"task": "<CAPTION_TO_PHRASE_GROUNDING>", "caption_index": g, "index": i})

    for g, entry in enumerate(perception["phrase_grounding"]):
        result = entry["result"]
        boxes = result.get("bboxes", [])[:MAX_BOXES_PER_PHRASE]
        labels = result.get("bboxes_labels", result.get("labels", []))
        for i, box in enumerate(boxes):
            add("open_vocabulary", labels[i] if i < len(labels) else entry["phrase"], box,
                {"task": "<OPEN_VOCABULARY_DETECTION>", "phrase": entry["phrase"], "index": i})

    return [p for p in proposals if box_area(p["box"]) > 1.0]


def cluster_identical_proposals(proposals):
    """Collapse proposals whose boxes are effectively the same rectangle.

    This runs BEFORE per-region perception and is a cost optimisation, not a
    consolidation decision: identical boxes produce identical crops, so running
    OCR and captioning on each of them separately would buy nothing. The real
    consolidation -- looser duplicates, context regions, nesting, evidence
    merging -- all happens afterwards, with the evidence in hand."""
    n = len(proposals)
    dsu, links = DisjointSet(n), []
    for i in range(n):
        for j in range(i + 1, n):
            overlap = iou(proposals[i]["box"], proposals[j]["box"])
            if overlap >= SEED_DEDUP_IOU:
                dsu.union(i, j)
                links.append({
                    "a": f"{proposals[i]['signal']}#{proposals[i]['index']}",
                    "b": f"{proposals[j]['signal']}#{proposals[j]['index']}",
                    "iou": round(overlap, 3),
                })
    return dsu.groups(n), links


def build_candidates(proposals, groups):
    candidates = []
    for cid, members in enumerate(groups, 1):
        parts = [proposals[i] for i in members]
        box = parts[0]["box"]
        for p in parts[1:]:
            box = union_box(box, p["box"])
        candidates.append({
            "candidate_id": cid,
            "box": box,
            "source_regions": [f"{p['signal']}#{p['index']}" for p in parts],
            "source_signals": sorted({p["signal"] for p in parts}),
            "source_proposals": [{"proposal_id": p["proposal_id"], "signal": p["signal"],
                                  "label_or_phrase": p["label"],
                                  "raw_output_reference": p["raw_output_reference"]}
                                 for p in parts],
            "od_labels": [p["label"] for p in parts if p["signal"] == "od"],
            "region_descriptions": [p["label"] for p in parts
                                    if p["signal"] == "dense_region_caption"],
            "grounded_phrases": [p["label"] for p in parts
                                 if p["signal"] in ("phrase_grounding", "open_vocabulary")
                                 and p["label"]],
            "crop_captions": [],
            "ocr_spans": [],
            "ocr_text": "",
            "status": "top_level",
            "parent_candidate": None,
            "containment_ratio": None,
            "child_regions": [],
            "merged_into": None,
            "decision_evidence": {},
            "conflicts": [],
            "conflict_tags": [],
        })
    return candidates


def descriptor_tokens(candidate):
    """Every word Florence used to DESCRIBE this region.

    Grounded phrases are excluded on purpose: they are queries that were sent
    to the grounding task, not descriptions the model volunteered about the
    region, so treating them as descriptions would let a query word contaminate
    the containment and conflict tests."""
    text = " ".join(candidate["od_labels"] + candidate["region_descriptions"]
                    + candidate["crop_captions"])
    return content_tokens(text)


def verify_grounding(candidate):
    """Florence-vs-Florence agreement check for regions that phrase grounding
    produced: does any signal describing the region mention the phrase the
    region was located from?

    A failed check never deletes the region -- grounding is exactly the source
    that recovers objects no other signal proposed, and dropping it on
    disagreement would reintroduce the recall problem. It is recorded so the
    knowledge base shows how well supported the region is."""
    if not candidate["grounded_phrases"]:
        candidate["grounding_verified"] = None
        return
    described = descriptor_tokens(candidate) + content_tokens(candidate["ocr_text"])
    supported = [p for p in candidate["grounded_phrases"]
                 if shares_term(content_tokens(p), described)]
    candidate["grounding_verified"] = bool(supported)
    candidate["verified_phrases"] = supported
    only_grounded = set(candidate["source_signals"]) <= {"phrase_grounding", "open_vocabulary"}
    if not supported and only_grounded:
        candidate["conflicts"].append(
            f"located only by grounding {[truncate(p, 30) for p in candidate['grounded_phrases'][:2]]}; "
            f"no other signal describing this region mentions them")
        candidate["conflict_tags"].append("grounding uncorroborated")


def mark_context_regions(candidates, image_size):
    """A region that covers a large share of the frame and overlaps smaller
    candidates is scene context, not an object in its own right. Purely
    relational -- it never asks what the region depicts. Never applied if it
    would leave the knowledge base empty."""
    w, h = image_size
    frame = float(w * h) or 1.0
    marked = []
    for c in candidates:
        fraction = box_area(c["box"]) / frame
        if fraction < CONTEXT_AREA_FRACTION:
            continue
        smaller = [o for o in candidates
                   if o is not c
                   and box_area(o["box"]) <= CONTEXT_CHILD_AREA_RATIO * box_area(c["box"])
                   and intersection_over_smaller(c["box"], o["box"]) >= CONTEXT_OVERLAP_IOS]
        if smaller:
            marked.append((c, fraction, len(smaller)))

    for c, fraction, count in marked:
        evidence = {"area_fraction": round(fraction, 3),
                    "overlapping_smaller_candidates": count}
        if len(marked) < len(candidates):
            c["status"] = "context_region"
        else:
            evidence["kept"] = ("every candidate qualified as context; suppressing them "
                                "would empty the knowledge base")
        c["decision_evidence"]["context_region"] = evidence


def attach_evidence(model, processor, device, image, candidates):
    """Per-region OCR consensus and crop caption for every candidate,
    including suppressed ones -- their evidence is kept for the audit and
    their text is still available for region association."""
    raw_ocr_runs, raw_captions = [], []
    for n, c in enumerate(candidates, 1):
        print(f"  per-region perception {n}/{len(candidates)} ...", end="\r", flush=True)
        spans, runs = ocr_region_consensus(model, processor, device, image, c["box"])
        c["ocr_spans"] = spans
        raw_ocr_runs.append({"candidate_id": c["candidate_id"],
                             "source_regions": c["source_regions"], "runs": runs})
        if INCLUDE_CROP_CAPTION:
            caption = caption_region(model, processor, device, image, c["box"])
            if caption:
                c["crop_captions"] = [caption]
            raw_captions.append({"candidate_id": c["candidate_id"], "caption": caption})
    print(" " * 48, end="\r")
    return raw_ocr_runs, raw_captions


def spans_text(spans):
    seen, parts = set(), []
    for span in spans:
        key = normalize(span["text"])
        if key and key not in seen:
            seen.add(key)
            parts.append(span["text"].strip())
    return " ".join(parts)


def merge_on_evidence(candidates):
    """Two regions that overlap AND carry near-identical Florence evidence are
    one object seen twice. Two independent signals are required -- geometry
    alone never merges anything here, so genuinely distinct objects that happen
    to overlap survive as separate objects."""
    active = [c for c in candidates if c["status"] == "top_level"]
    dsu, notes = DisjointSet(len(active)), []
    for i in range(len(active)):
        for j in range(i + 1, len(active)):
            a, b = active[i], active[j]
            inner = intersection_over_smaller(a["box"], b["box"])
            overlap = iou(a["box"], b["box"])
            areas = sorted([box_area(a["box"]), box_area(b["box"])])
            size_ratio = areas[0] / areas[1] if areas[1] > 0 else 0.0

            # Geometric duplicate: the same rectangle proposed by different
            # signals. A higher-recall pool produces many of these, so the test
            # stays strict -- near-equal size as well as overlap, never mere
            # proximity, so that adjacent objects are not swallowed.
            if overlap >= IOU_DUPLICATE or (inner >= DUP_CONTAINMENT and size_ratio >= DUP_AREA_RATIO):
                dsu.union(i, j)
                notes.append({"a": a["candidate_id"], "b": b["candidate_id"],
                              "reason": f"near-identical regions (IoU {overlap:.2f}, "
                                        f"intersection-over-smaller {inner:.2f}, "
                                        f"size ratio {size_ratio:.2f})"})
                continue

            if inner < MERGE_MIN_IOS:
                continue
            ocr_a, ocr_b = content_tokens(a["ocr_text"]), content_tokens(b["ocr_text"])
            cap_a = content_tokens(" ".join(a["crop_captions"]))
            cap_b = content_tokens(" ".join(b["crop_captions"]))
            text_sim = (jaccard(ocr_a, ocr_b)
                        if len(ocr_a) >= MERGE_MIN_TOKENS and len(ocr_b) >= MERGE_MIN_TOKENS
                        else None)
            cap_sim = (jaccard(cap_a, cap_b)
                       if len(cap_a) >= MERGE_MIN_TOKENS and len(cap_b) >= MERGE_MIN_TOKENS
                       else None)
            reason = None
            if text_sim is not None and text_sim >= MERGE_MIN_OCR_SIM:
                reason = (f"overlapping regions (intersection-over-smaller {inner:.2f}) "
                          f"with near-identical text evidence (similarity {text_sim:.2f})")
            elif (cap_sim is not None and cap_sim >= MERGE_MIN_CAPTION_SIM
                  and inner >= NEST_CONTAINMENT):
                reason = (f"overlapping regions (intersection-over-smaller {inner:.2f}) "
                          f"with near-identical crop descriptions (similarity {cap_sim:.2f})")
            if reason:
                dsu.union(i, j)
                notes.append({"a": a["candidate_id"], "b": b["candidate_id"], "reason": reason})

    for group in dsu.groups(len(active)):
        if len(group) < 2:
            continue
        keep = active[group[0]]
        for k in group[1:]:
            other = active[k]
            keep["box"] = union_box(keep["box"], other["box"])
            keep["source_regions"] += other["source_regions"]
            keep["source_signals"] = sorted(set(keep["source_signals"]) | set(other["source_signals"]))
            keep["od_labels"] += other["od_labels"]
            keep["region_descriptions"] += other["region_descriptions"]
            keep["crop_captions"] += other["crop_captions"]
            keep["ocr_spans"] += other["ocr_spans"]
            keep["ocr_text"] = spans_text(keep["ocr_spans"])
            other["status"] = "merged_duplicate"
            other["merged_into"] = keep["candidate_id"]
            reason = next((n["reason"] for n in notes
                           if {n["a"], n["b"]} == {keep["candidate_id"], other["candidate_id"]}),
                          "merged into an overlapping region with matching evidence")
            other["decision_evidence"]["merged"] = reason
            keep["decision_evidence"].setdefault("absorbed_regions", []).append(
                {"candidate_id": other["candidate_id"], "reason": reason})
    return notes


def resolve_nesting(candidates):
    """Decide, from perception evidence alone, whether a contained region is a
    separate object or part of the region around it -- a component, printed
    artwork, or a decoration. Ambiguity is preserved: when the vote is close
    the region STAYS top-level and the doubt is recorded."""
    order = sorted([c for c in candidates if c["status"] == "top_level"],
                   key=lambda c: box_area(c["box"]))
    for child in order:
        if child["status"] != "top_level":
            continue
        parent, ratio = None, 0.0
        for other in candidates:
            if other is child or other["status"] != "top_level":
                continue
            if box_area(other["box"]) <= box_area(child["box"]):
                continue
            value = containment(child["box"], other["box"])
            if value > ratio:
                parent, ratio = other, value
        if parent is None:
            continue

        area_ratio = box_area(child["box"]) / box_area(parent["box"])
        if ratio < NEST_AMBIGUOUS_FLOOR or area_ratio > NEST_MAX_AREA_RATIO:
            continue
        if ratio < NEST_CONTAINMENT:
            child["conflicts"].append(
                f"overlaps region {parent['candidate_id']} ({ratio:.2f}) without clear "
                f"containment; kept separate")
            child["conflict_tags"].append("overlaps another object")
            child["decision_evidence"]["unresolved_overlap"] = {
                "other_candidate": parent["candidate_id"], "containment": round(ratio, 3)}
            continue

        # Asymmetric on purpose: the child contributes only its identity-bearing
        # outputs (<OD> label, region description), the parent contributes
        # everything it says about itself. The question being asked is "does the
        # surrounding region's description mention what this region is called?",
        # and matching the child's whole crop caption instead would fire on
        # incidental scene words the two captions happen to share.
        parent_tokens = descriptor_tokens(parent)
        child_labels = content_tokens(" ".join(child["od_labels"] + child["region_descriptions"]))
        described_by_parent = bool(child_labels) and shares_term(child_labels, parent_tokens)
        parent_ocr = set(content_tokens(parent["ocr_text"]))
        own_text = [t for t in content_tokens(child["ocr_text"])
                    if not any(token_match(t, p) for p in parent_ocr)]

        votes, demote, promote = [], 0, 0
        if described_by_parent:
            demote += 3
            votes.append("the surrounding region's own description names this region's terms")
        if area_ratio <= NEST_MINUTE_AREA_RATIO:
            demote += 2
            votes.append(f"minute relative area ({area_ratio:.2f})")
        elif area_ratio <= NEST_TINY_AREA_RATIO:
            demote += 1
            votes.append(f"very small relative area ({area_ratio:.2f})")
        if ratio >= 0.95:
            demote += 1
            votes.append(f"almost total containment ({ratio:.2f})")
        # Weak on purpose: two signals outlining the same pixels is evidence
        # that the REGION exists, which is not in dispute here -- it is only
        # weak evidence that the region is an object rather than a part.
        if len(child["source_signals"]) >= 2:
            promote += 1
            votes.append("proposed independently by more than one Florence signal")
        if len(own_text) >= 2:
            promote += 2
            votes.append(f"carries text absent from the surrounding region ({own_text[:4]})")

        evidence = {"parent_candidate": parent["candidate_id"],
                    "containment_ratio": round(ratio, 3),
                    "area_ratio": round(area_ratio, 3),
                    "demote_score": demote, "promote_score": promote, "votes": votes}
        child["decision_evidence"]["nesting"] = evidence
        child["parent_candidate"] = parent["candidate_id"]
        child["containment_ratio"] = round(ratio, 3)

        if demote - promote >= NEST_DECISION_MARGIN:
            child["status"] = "nested_suppressed"
            parent["child_regions"].append(child["candidate_id"])
            for span in child["ocr_spans"]:
                moved = dict(span)
                moved["source"] = "nested_child_region"
                moved["from_candidate"] = child["candidate_id"]
                parent["ocr_spans"].append(moved)
            parent["ocr_text"] = spans_text(parent["ocr_spans"])
        elif promote - demote >= NEST_DECISION_MARGIN:
            evidence["decision"] = "kept as a separate object"
        else:
            evidence["decision"] = "ambiguous; kept as a separate object"
            child["conflicts"].append(
                f"contained in region {parent['candidate_id']} ({ratio:.2f}); part-of evidence "
                f"inconclusive, kept separate")
            child["conflict_tags"].append("may be part of another object")


def reassociate_region_text(candidates, image_size):
    """Text read inside a suppressed context region still belongs somewhere.
    Attach each span to the object that contains it, or to the single object
    close enough to be unambiguous. Anything else is logged as unattributed --
    never invented into an object."""
    w, h = image_size
    max_distance = SPAN_ATTACH_DIST_FRAC * math.hypot(w, h)
    tops = [c for c in candidates if c["status"] == "top_level"]
    unattributed = []
    received = {}
    for source in candidates:
        if source["status"] != "context_region":
            continue
        for span in source["ocr_spans"]:
            best, best_value = None, 0.0
            for target in tops:
                value = containment(span["box"], target["box"])
                if value > best_value:
                    best, best_value = target, value
            if best is None or best_value < SPAN_ATTACH_CONTAINMENT:
                near = [t for t in tops if box_gap(span["box"], t["box"]) <= max_distance]
                best = near[0] if len(near) == 1 else None
                if best is None:
                    unattributed.append({"text": span["text"],
                                         "from_candidate": source["candidate_id"]})
                    continue
                note = "proximity"
            else:
                note = f"containment {best_value:.2f}"
            moved = dict(span)
            moved["source"] = "context_region_reassociation"
            moved["from_candidate"] = source["candidate_id"]
            moved["association"] = note
            best["ocr_spans"].append(moved)
            received.setdefault(best["candidate_id"], []).append(
                {"text": span["text"], "from_candidate": source["candidate_id"],
                 "association": note})
    for c in tops:
        c["ocr_text"] = spans_text(c["ocr_spans"])
        moved = received.get(c["candidate_id"])
        if moved:
            c["decision_evidence"]["reassociated_text"] = moved
            c["conflicts"].append(
                f"{len(moved)} text span(s) re-associated from a larger region; they may "
                f"belong to a neighbouring object")
            c["conflict_tags"].append("some text may belong to a neighbouring object")
    return unattributed


def detect_conflicts(candidate):
    """Record where Florence contradicts itself. No signal is preferred, no
    disagreement is resolved -- the knowledge base shows the uncertainty."""
    od_label = " / ".join(dict.fromkeys(candidate["od_labels"]))
    region = " | ".join(dict.fromkeys(candidate["region_descriptions"]))
    crop = " | ".join(dict.fromkeys(candidate["crop_captions"]))

    distinct_od = list(dict.fromkeys(candidate["od_labels"]))
    if len(distinct_od) > 1:
        candidate["conflicts"].append(
            f"<OD> gave more than one label for this region: {distinct_od}")

    pairs = [("<OD> label", od_label, "crop description", crop),
             ("<OD> label", od_label, "region description", region),
             ("crop description", crop, "region description", region)]
    for name_a, text_a, name_b, text_b in pairs:
        if not text_a or not text_b:
            continue
        if not shares_term(content_tokens(text_a), content_tokens(text_b)):
            candidate["conflicts"].append(
                f"{name_a} and {name_b} disagree "
                f"({truncate(text_a, 45)!r} vs {truncate(text_b, 45)!r})")
            candidate["conflict_tags"].append("description signals disagree")
    return od_label, region, crop


def consolidate_objects(proposals, image_size, model, processor, device, image):
    """Raw proposal pool in, object-centric candidates out. The user's question
    is not a parameter of this function and cannot influence it."""
    groups, identical_links = cluster_identical_proposals(proposals)
    candidates = build_candidates(proposals, groups)

    dropped = []
    if len(candidates) > MAX_CANDIDATE_REGIONS:
        # Cost ceiling, applied by region size so the cut is not arbitrary.
        # Reported, never silent.
        candidates.sort(key=lambda c: -box_area(c["box"]))
        dropped = [c["candidate_id"] for c in candidates[MAX_CANDIDATE_REGIONS:]]
        candidates = candidates[:MAX_CANDIDATE_REGIONS]
        candidates.sort(key=lambda c: c["candidate_id"])

    raw_ocr_runs, raw_captions = attach_evidence(model, processor, device, image, candidates)
    for c in candidates:
        c["ocr_text"] = spans_text(c["ocr_spans"])
        verify_grounding(c)
    mark_context_regions(candidates, image_size)
    merge_notes = merge_on_evidence(candidates)
    resolve_nesting(candidates)
    unattributed = reassociate_region_text(candidates, image_size)

    if not any(c["status"] == "top_level" for c in candidates) and candidates:
        # Safety net: consolidation must never delete perception outright.
        fallback = max(candidates, key=lambda c: box_area(c["box"]))
        fallback["status"] = "top_level"
        fallback["conflicts"].append(
            "restored as the only object; every candidate had been suppressed")

    for c in candidates:
        if c["status"] == "top_level":
            detect_conflicts(c)

    counts = {}
    for p in proposals:
        counts[p["signal"]] = counts.get(p["signal"], 0) + 1
    counts["total"] = len(proposals)

    summary = {
        "proposals": [{"proposal_id": p["proposal_id"],
                       "source": f"{p['signal']}#{p['index']}",
                       "label_or_phrase": p["label"],
                       "raw_output_reference": p["raw_output_reference"]}
                      for p in proposals],
        "proposal_counts": counts,
        "regions_over_cost_ceiling": dropped,
        "identical_proposal_links": identical_links,
        "evidence_merges": merge_notes,
        "unattributed_text": unattributed,
        "raw_ocr_runs": raw_ocr_runs,
        "raw_crop_captions": raw_captions,
    }
    return candidates, summary


# ---------------------------------------------------------------------------
# STAGE 3 -- VISUAL KNOWLEDGE BASE. Built once, shared verbatim by both
# pipelines. Domain-independent fields only: no field encodes price, expiry,
# safety, edibility, or function, because those are semantic judgements.
# Bounding boxes are structurally absent, not merely unused.
# ---------------------------------------------------------------------------

def build_vkb(candidates):
    entries = []
    tops = [c for c in candidates if c["status"] == "top_level"]
    for i, c in enumerate(sorted(tops, key=lambda c: c["candidate_id"]), 1):
        od_label = " / ".join(dict.fromkeys(c["od_labels"]))
        region = " | ".join(dict.fromkeys(c["region_descriptions"]))
        crop = " | ".join(dict.fromkeys(c["crop_captions"]))
        verified_list = list(dict.fromkeys(c.get("verified_phrases") or []))
        all_phrases = list(dict.fromkeys(c["grounded_phrases"]))
        # Shortest corroborated phrase: the most label-like of the queries that
        # another Florence signal agreed with. Purely a length comparison.
        verified = min(verified_list, key=len) if verified_list else ""
        ordered = verified_list + [p for p in all_phrases if p not in verified_list]
        grounded = " / ".join(ordered[:MAX_RENDERED_PHRASES])
        if od_label:
            category, source = od_label, "od_label"
        elif region:
            category, source = region, "region_description"
        elif verified:
            # A grounded phrase is short and label-like, but it is a query, so
            # it only names the object once another signal has corroborated it.
            category, source = verified, "grounded_phrase"
        elif crop:
            category, source = crop, "crop_description"
        else:
            category, source = "unlabelled region", "none"
        entries.append({
            "id": i,
            "category": truncate(category),
            "category_source": source,
            "od_label": truncate(od_label),
            "ocr": truncate(c["ocr_text"]),
            "crop_caption": truncate(crop),
            "dense_region_caption": truncate(region),
            "grounded_phrases": truncate(grounded),
            "evidence": {
                "od": bool(od_label),
                "ocr": bool(c["ocr_text"]),
                "crop_caption": bool(crop),
                "dense_region_caption": bool(region),
                "phrase_grounding": bool(grounded),
                "grounding_corroborated": c.get("grounding_verified"),
            },
            "conflicts": list(dict.fromkeys(c["conflicts"])),
            "conflict_tags": list(dict.fromkeys(c["conflict_tags"])),
            "source_regions": list(dict.fromkeys(c["source_regions"])),
            "candidate_id": c["candidate_id"],
        })
    return entries


def render_entry(entry):
    """One object's record as the reasoner sees it.

    Empty fields and the field the category was copied from are omitted rather
    than printed as 'none' or printed twice. That is a prompt-budget decision,
    not a content one: a higher-recall knowledge base holds many more objects,
    and phi-2's context is 2048 tokens. Nothing is lost -- the full record for
    every object, including every empty field, stays in the saved JSON."""
    lines = [f"Object {entry['id']}:"]
    source = entry["category_source"]
    suffix = "" if source == "od_label" else f" (from {source})"
    lines.append(f"  category: {entry['category']}{suffix}")
    if entry["ocr"]:
        lines.append(f"  OCR: {entry['ocr']}")
    if entry["crop_caption"] and source != "crop_description":
        lines.append(f"  crop_description: {entry['crop_caption']}")
    if entry["dense_region_caption"] and source != "region_description":
        lines.append(f"  region_description: {entry['dense_region_caption']}")
    if entry["grounded_phrases"] and source != "grounded_phrase":
        lines.append(f"  grounded_phrases: {entry['grounded_phrases']}")
    shown = entry["conflicts"][:MAX_RENDERED_CONFLICTS]
    extra = len(entry["conflicts"]) - len(shown)
    if shown:
        conflicts = "; ".join(shown)
        if extra > 0:
            conflicts += f" (+{extra} more recorded in the audit log)"
        lines.append(f"  perception_conflicts: {conflicts}")
    return "\n".join(lines)


def render_vkb(vkb):
    return "\n".join(render_entry(e) for e in vkb)


def concise_description(entry):
    """One visual description per object for the compact view.

    Deterministic: prefer the region-level description, then the crop caption,
    then the first grounded phrase; skip whichever one the category was already
    copied from, and skip repeated segments of a description that Florence
    emitted more than once. It never inspects the question and never judges
    which description is more useful for a task -- only which is not redundant."""
    category = normalize(entry["category"])
    for field in ("dense_region_caption", "crop_caption", "grounded_phrases"):
        text = (entry[field] or "").split(" | ")[0].split(" / ")[0].strip()
        key = normalize(text)
        if not key or key in category or category in key:
            continue
        return text
    return ""


def render_entry_for_phi2(entry):
    lines = [f"Object {entry['id']}:", f"  category: {entry['category']}"]
    if entry["ocr"]:
        lines.append(f"  OCR: {entry['ocr']}")
    description = concise_description(entry)
    if description:
        lines.append(f"  description: {description}")
    tags = entry.get("conflict_tags") or []
    if tags:
        lines.append(f"  uncertainty: {'; '.join(tags[:MAX_RENDERED_CONFLICTS])}")
    return "\n".join(lines)


def render_vkb_for_phi2(vkb):
    """Compact serialization of the SAME knowledge base for the reasoner.

    The Visual Knowledge Base itself is not changed by this function: no object
    is removed, no OCR is altered, and the full record is what gets printed and
    saved. This drops only bookkeeping that a reasoner cannot use -- the
    category's provenance, source regions, evidence flags, repeated
    descriptions, duplicate phrases -- and replaces the long conflict sentences
    with the short uncertainty markers recorded alongside them.

    It is built from the VKB alone, before the question is read, identically
    for every task and every domain. Phi-2 plays no part in producing it."""
    return "\n".join(render_entry_for_phi2(e) for e in vkb)


# ---------------------------------------------------------------------------
# SECTION 1 -- perception, consolidation, knowledge base.
# ---------------------------------------------------------------------------

def summary_counts(proposals):
    counts = {}
    for p in proposals:
        counts[p["signal"]] = counts.get(p["signal"], 0) + 1
    return counts


def proposal_recall_warning(perception, vkb):
    """Structural warning that the proposal stage under-covered the scene.

    Built only from Florence's own outputs: if the model's own captions yield
    several distinct object phrases and grounding located regions for them, yet
    consolidation ends with at most one object, the pool was probably too thin.
    No ground truth, no expected object count, no domain knowledge."""
    grounded = []
    for entry in perception["caption_grounding"] + perception["phrase_grounding"]:
        for label in entry["result"].get("labels", []) or entry["result"].get("bboxes_labels", []):
            key = normalize(label)
            if key and not any(shares_term(content_tokens(key), content_tokens(g))
                               for g in grounded):
                grounded.append(label)
    distinct = [p for p in perception["discovered_phrases"]]
    if len(vkb) <= 1 and (len(distinct) >= 2 or len(grounded) >= 2):
        return {
            "warning": True,
            "distinct_caption_phrases": distinct,
            "distinct_grounded_phrases": grounded[:12],
            "top_level_objects": len(vkb),
            "message": ("Scene-level Florence captions refer to multiple distinct object "
                        "phrases, but the proposal/consolidation pipeline produced "
                        f"{len(vkb)} top-level object(s). Possible perception "
                        "proposal-recall failure."),
        }
    return {"warning": False, "distinct_caption_phrases": distinct,
            "distinct_grounded_phrases": grounded[:12], "top_level_objects": len(vkb)}


def section_1_perception(model, processor, device, image):
    header("SECTION 1A - RAW FLORENCE PERCEPTION")
    perception = run_scene_perception(model, processor, device, image)
    scene = perception["whole_image_tasks"]

    print("\nScene captions:")
    for task_token, label in WHOLE_IMAGE_TASKS:
        print(f"\n  [{task_token}] {label}")
        print("  " + str(scene[task_token]))

    print("\nOD proposals:")
    od = perception["od"]
    if od.get("labels"):
        for i, label in enumerate(od["labels"], 1):
            print(f"  od#{i}. {label}")
    else:
        print("  none -- <OD> detected no objects")

    print("\nDense-region proposals:")
    dense = perception["dense_region_caption"]
    if dense.get("labels"):
        for i, label in enumerate(dense["labels"], 1):
            print(f"  dense_region_caption#{i}. {label}")
    else:
        print("  none -- <DENSE_REGION_CAPTION> returned no regions")

    print("\nRegion proposals:")
    if perception["region_proposal_note"]:
        print(f"  {perception['region_proposal_note']}")
    count = len(perception["region_proposal"].get("bboxes", []))
    print(f"  {count} unlabelled region(s) from <REGION_PROPOSAL>"
          if count else "  none returned")

    print("\nCaption-derived phrases:")
    if perception["discovered_phrases"]:
        for i, phrase in enumerate(perception["discovered_phrases"], 1):
            print(f"  phrase#{i}. {phrase}")
    else:
        print("  none extracted from Florence's captions")

    print("\nPhrase-grounded proposals:")
    if perception["grounding_note"]:
        print(f"  {perception['grounding_note']}")
    for entry in perception["caption_grounding"]:
        labels = entry["result"].get("labels", [])
        print(f"  <CAPTION_TO_PHRASE_GROUNDING> on {truncate(entry['caption'], 60)!r}: "
              f"{len(labels)} region(s) -> {list(dict.fromkeys(labels))}")
    for entry in perception["phrase_grounding"]:
        labels = entry["result"].get("bboxes_labels", entry["result"].get("labels", []))
        print(f"  <OPEN_VOCABULARY_DETECTION> on {entry['phrase']!r}: "
              f"{len(labels)} region(s)")

    proposals = collect_proposals(perception, (image.width, image.height))

    header("SECTION 1B - PROPOSAL SUMMARY")
    counts = dict(summary_counts(proposals))
    print("\nProposal counts:\n")
    for signal in ["od", "dense_region_caption", "region_proposal",
                   "phrase_grounding", "open_vocabulary"]:
        print(f"  {signal}: {counts.get(signal, 0)}")
    print(f"\nTotal raw proposals: {len(proposals)}")

    candidates, summary = consolidate_objects(
        proposals, (image.width, image.height), model, processor, device, image)

    header("SECTION 1C - OBJECT CONSOLIDATION")
    tops = [c for c in candidates if c["status"] == "top_level"]
    print(f"\nDistinct candidate regions after identical-box dedup: {len(candidates)}")
    if summary["regions_over_cost_ceiling"]:
        print(f"Regions dropped at the {MAX_CANDIDATE_REGIONS}-region cost ceiling: "
              f"{summary['regions_over_cost_ceiling']}")
    print(f"Consolidated top-level objects: {len(tops)}")

    for c in tops:
        print(f"\nObject candidate {c['candidate_id']}")
        print(f"  sources: {', '.join(dict.fromkeys(c['source_regions']))}")
        print(f"  OCR: {c['ocr_text'] or 'none (nothing survived consensus filtering)'}")
        print(f"  crop caption: {' | '.join(c['crop_captions']) if c['crop_captions'] else 'none'}")
        print(f"  conflicts: {'; '.join(dict.fromkeys(c['conflicts'])) if c['conflicts'] else 'none'}")

    suppressed = [c for c in candidates if c["status"] != "top_level"]
    print("\nSuppressed / nested regions:")
    if not suppressed:
        print("  none")
    for c in suppressed:
        detail = c["decision_evidence"]
        if c["status"] == "context_region":
            ev = detail["context_region"]
            why = (f"covers {ev['area_fraction']:.0%} of the frame and overlaps "
                   f"{ev['overlapping_smaller_candidates']} smaller candidate(s)")
        elif c["status"] == "nested_suppressed":
            ev = detail["nesting"]
            why = (f"contained in candidate {ev['parent_candidate']} "
                   f"(containment {ev['containment_ratio']}, area ratio {ev['area_ratio']}, "
                   f"demote {ev['demote_score']} vs promote {ev['promote_score']}): "
                   f"{'; '.join(ev['votes'])}")
        else:
            why = detail.get("merged", "merged")
        print(f"  candidate {c['candidate_id']} ({', '.join(dict.fromkeys(c['source_regions']))}) "
              f"-> {c['status']}: {why}")

    if summary["unattributed_text"]:
        print("\nText that could not be associated with any object:")
        for item in summary["unattributed_text"]:
            print(f"  {item['text']!r} (from candidate {item['from_candidate']})")

    vkb = build_vkb(candidates)
    vkb_text = render_vkb(vkb)
    recall = proposal_recall_warning(perception, vkb)

    header("SECTION 1D - VISUAL KNOWLEDGE BASE")
    print()
    print(vkb_text if vkb_text else "  (empty -- Florence perceived no objects)")
    if recall["warning"]:
        print(f"\nWARNING:\n{recall['message']}")

    raw_perception = {
        "whole_image_tasks": scene,
        "od": od,
        "dense_region_caption": dense,
        "region_proposal": perception["region_proposal"],
        "region_proposal_note": perception["region_proposal_note"],
        "discovered_phrases": perception["discovered_phrases"],
        "caption_grounding": perception["caption_grounding"],
        "phrase_grounding": perception["phrase_grounding"],
        "grounding_note": perception["grounding_note"],
        "ocr_runs": summary["raw_ocr_runs"],
        "crop_captions": summary["raw_crop_captions"],
    }
    consolidation = {
        "consolidated_objects": [c for c in candidates if c["status"] == "top_level"],
        "nested_or_suppressed_regions": [c for c in candidates if c["status"] != "top_level"],
        "conflicts": [{"candidate_id": c["candidate_id"], "conflicts": list(dict.fromkeys(c["conflicts"]))}
                      for c in candidates if c["conflicts"]],
        "raw_proposals": summary["proposals"],
        "proposal_counts": summary["proposal_counts"],
        "regions_over_cost_ceiling": summary["regions_over_cost_ceiling"],
        "identical_proposal_links": summary["identical_proposal_links"],
        "evidence_merges": summary["evidence_merges"],
        "unattributed_text": summary["unattributed_text"],
        "proposal_recall": recall,
    }
    return raw_perception, consolidation, candidates, vkb, vkb_text


# ---------------------------------------------------------------------------
# SECTION 2 -- weakest baseline: complex question straight into Florence.
#
# A response counts as an answer only if it names something Florence itself
# perceived. Echoing the question back -- including the glued word salad
# Florence produces when it re-emits the prompt -- is not an answer. The test
# is lexical throughout and never consults ground truth.
# ---------------------------------------------------------------------------

def is_question_echo(text, question):
    """True when the output can be reassembled out of a few long literal
    chunks of the question. Catches verbatim echoes, repeated echoes, and
    malformed concatenations such as 'safe beveragethat is sealedand'."""
    out, asked = compact(text), compact(question)
    if not out:
        return True
    i, chunks = 0, 0
    while i < len(out):
        best = 0
        for j in range(len(out), i, -1):
            if out[i:j] in asked:
                best = j - i
                break
        if best < MIN_ECHO_CHUNK:
            return False
        i += best
        chunks += 1
        if chunks > MAX_ECHO_CHUNKS:
            return False
    return True


def vkb_vocabulary(vkb):
    tokens = []
    for entry in vkb:
        tokens += content_tokens(" ".join([entry["category"], entry["od_label"], entry["ocr"],
                                           entry["crop_caption"], entry["dense_region_caption"]]))
    return set(tokens)


def evaluate_direct_output(text_only, loc_count, question, vkb):
    if not text_only.strip():
        return ("failure", "NO TASK-LEVEL ANSWER", [],
                "Florence emitted no text at all"
                + (f", only {loc_count} coordinate token(s)." if loc_count else "."))

    if is_question_echo(text_only, question):
        return ("failure", "NO TASK-LEVEL ANSWER", [],
                "The output is the question echoed back (possibly repeated or with words "
                "concatenated), naming nothing Florence perceived"
                + (f"; {loc_count} coordinate token(s) accompanied it." if loc_count else "."))

    vocabulary = vkb_vocabulary(vkb)
    asked = set(normalize(question).split())
    grounded = [t for t in content_tokens(text_only)
                if not any(token_match(t, q) for q in asked)
                and any(token_match(t, v) for v in vocabulary)]

    if grounded:
        return ("success", "TASK-LEVEL RESPONSE RETURNED", grounded,
                f"The output names {sorted(set(grounded))}, which appear in Florence's own "
                f"perception of this image and not in the question.")
    return ("failure", "NO TASK-LEVEL ANSWER", [],
            "The output names nothing that appears in Florence's own perception of this "
            "image, so no perceived object was identified"
            + (f"; {loc_count} coordinate token(s) were emitted instead." if loc_count else "."))


def section_2_direct_florence(model, processor, device, image, question, vkb):
    header("SECTION 2 - DIRECT FLORENCE BASELINE")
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

    status, verdict, grounded, note = evaluate_direct_output(
        text_only, len(loc_bins), question, vkb)

    print(f"\nVerdict:\n{verdict}")
    print(f"\n{note}")

    return {"prompt": question, "raw_output": raw, "text_only": text_only,
            "coordinate_tokens": len(loc_bins), "decoded_bbox": bbox,
            "grounded_terms": sorted(set(grounded)),
            "answer": text_only if status == "success" else None,
            "verdict": verdict, "note": note, "status": status}


# ---------------------------------------------------------------------------
# SECTION 3 -- PIPELINE A: Florence-2 WITHOUT Phi-2.
#
# There is deliberately no reasoning module here and no rule-based stand-in
# for one: no keyword rules, no dictionaries, no candidate filtering. The only
# test applied is structural -- how many objects does the VKB contain -- which
# involves no interpretation of the task text.
# ---------------------------------------------------------------------------

def section_3_pipeline_a_without_phi2(vkb, vkb_text, question):
    header("SECTION 3 - FLORENCE WITHOUT PHI-2")
    print("\nVisual Knowledge Base:\n")
    print(vkb_text if vkb_text else "  (empty)")
    print(f"\nQuestion:\n\"{question}\"")
    print("\nPhi-2:\nDISABLED")

    if not vkb:
        reason = ("Florence perception produced no objects, so the Visual Knowledge "
                  "Base is empty and there is nothing to report.")
    else:
        reason = (f"The Visual Knowledge Base lists {len(vkb)} object(s) with their "
                  f"categories, any text read off them, their descriptions and the "
                  f"perception conflicts found. Determining which of them, if any, "
                  f"satisfies the task requires interpreting the natural-language task "
                  f"against what each object is and does. That is semantic reasoning, "
                  f"the module disabled in this pipeline, and no rule-based substitute "
                  f"is used.")

    # Note there is no branch that can succeed. That is the structural claim
    # this ablation makes, not a shortcut: relating ANY object to the task --
    # even when only one was perceived -- is a semantic judgement, and this
    # pipeline has nothing that can make one. Perception is reported in full
    # above; only the task-level answer is withheld.
    print("\nResult:\nNO TASK-LEVEL ANSWER")
    print("\nReason:\nSemantic reasoning module is disabled.")
    print(f"\n{reason}")

    return {"visual_kb": vkb_text, "phi2_enabled": False, "answer": None,
            "objects_perceived": len(vkb), "failure_reason": reason,
            "status": "failure", "outcome": "no_semantic_reasoner",
            "result_class": "no_semantic_reasoner"}


# ---------------------------------------------------------------------------
# SECTION 4 -- PIPELINE B: Florence-2 + Phi-2.
#
# Phi-2 is the entire reasoning layer: it interprets the task, decides which
# objects qualify, and makes the final selection. Python builds the prompt,
# parses three lines out of the reply, checks that the chosen ID exists, and
# checks that the quoted evidence really occurs in that object's record. No
# repair, no fallback, no second guess, and no judgement about whether the
# chosen object is right.
#
# One prompt serves every domain. The few-shot examples use objects and tasks
# that appear in no test case, so no answer can leak in through the prompt;
# they teach output format, ID selection, and that answering "none" is
# allowed. One example ends in "none" for exactly that reason.
# ---------------------------------------------------------------------------

# The "Answer: Object N" wording is deliberate. With "Selected Object: N",
# phi-2 reliably emitted a blank where the number belonged -- it wrote the
# reasoning but never the ID, so every run parsed as a failure. Anchoring the
# slot with the word "Object", which already appears throughout the knowledge
# base, fixes that. This is a formatting fix so the reply is parseable at all;
# the prompt was not tuned toward any particular answer.
PHI2_INSTRUCTION = """Instruct: You are given object-level observations extracted from an image.

Each object may include:
- object category
- OCR text
- a short visual description
- an uncertainty note from the perception stage

Use only these observations plus ordinary commonsense semantic knowledge. Solve the user's task.

The task may involve identifying relevant object types, interpreting object affordances, \
checking visible textual constraints, comparing visible attributes, or excluding invalid candidates.

Do not assume every object observation is correct. If the evidence is contradictory or \
insufficient, you may answer none.

Reply with exactly three lines:
Answer: Object N
Evidence: <short literal phrase copied from that object's record>
Reasoning: <one concise explanation>

If no object can be reliably selected, reply:
Answer: none
Evidence: none
Reasoning: <brief reason>

Do not output a long chain of thought.

Objects:
Object 1:
  category: umbrella
  description: a closed umbrella leaning against a wall
Object 2:
  category: helmet
  OCR: SIZE M CERTIFIED
  description: white bicycle helmet with straps
Object 3:
  category: rug
  description: grey woven floor rug
  uncertainty: description signals disagree

Task: Find something that would keep rain off my head.
Answer: Object 1
Evidence: black umbrella with a curved handle
Reasoning: An umbrella is made to be held overhead and shed rain, which neither of the \
other objects does.

Objects:
Object 1:
  category: piano
  description: wooden upright piano
Object 2:
  category: curtain
  description: blue curtain hanging by a window

Task: Find something I can use to inflate a bicycle tyre.
Answer: none
Evidence: none
Reasoning: Neither a piano nor a curtain can move air into a tyre.

Objects:
"""


def resolve_named_object(name, vkb):
    """Phi-2 sometimes answers with an object's name instead of its number.
    Find which knowledge-base record it was referring to by literal string
    matching over the Florence-derived text.

    This resolves a REFERENCE, it does not make a decision: Phi-2 has already
    chosen. Every matching ID is returned, so an ambiguous name stays visible
    as ambiguity instead of being silently narrowed to one object."""
    key = normalize(name)
    if not key:
        return []
    hits = []
    for entry in vkb:
        haystack = normalize(" ".join([entry["category"], entry["od_label"], entry["ocr"],
                                       entry["crop_caption"], entry["dense_region_caption"]]))
        if key in haystack:
            hits.append(entry["id"])
    return hits


def parse_phi2_answer(raw, vkb):
    """Parse Phi-2's reply and locate the object it names. Returns
    (object_id, evidence, reasoning, resolution, status, outcome, failure_reason).

    Everything here is string handling. The checks Python performs -- does
    this ID exist, does this name refer to exactly one record, does the quoted
    evidence occur in that record -- are questions about the knowledge base,
    not about the task. Whether the chosen object is a *good* answer is left
    in the reasoning line for the reader to judge."""
    valid_ids = {e["id"] for e in vkb}
    # [^\S\n]* keeps each capture on its own line -- plain \s* would step over
    # the newline and let a blank "Answer:" swallow the next line.
    r = re.search(r"reasoning\s*:[^\S\n]*([^\n]*)", raw, re.I)
    reasoning = r.group(1).strip() if r else ""
    e = re.search(r"evidence\s*:[^\S\n]*([^\n]*)", raw, re.I)
    evidence = e.group(1).strip().strip('"').strip("'").strip() if e else ""

    m = re.search(r"answer\s*:[^\S\n]*([^\n]*)", raw, re.I)
    answer_text = m.group(1).strip().strip(".").strip() if m else ""
    if not answer_text:
        return (None, evidence, reasoning, None, "failure", "unparseable",
                "Phi-2 produced no parseable 'Answer:' line.")

    if re.fullmatch(r"(none|no|nothing|n/a)", answer_text, re.I):
        return (None, evidence, reasoning, None, "failure", "declined_none",
                "Phi-2 reported that no object in the Visual Knowledge Base satisfies the task.")

    if re.fullmatch(r"object", answer_text, re.I):
        return (None, evidence, reasoning, None, "failure", "unparseable",
                "Phi-2 wrote 'Answer: Object' but gave no object number.")

    id_match = re.match(r"(?:object\s*)?(\d+)\b", answer_text, re.I)
    if id_match:
        obj_id, resolution = int(id_match.group(1)), "explicit object ID"
    else:
        hits = resolve_named_object(answer_text, vkb)
        if not hits:
            return (None, evidence, reasoning, None, "failure", "invalid_reference",
                    f"Phi-2 answered {answer_text!r}, which matches no object in the "
                    f"Visual Knowledge Base.")
        if len(hits) > 1:
            return (None, evidence, reasoning, None, "failure", "invalid_reference",
                    f"Phi-2 answered {answer_text!r}, which matches Objects {hits} in the "
                    f"Visual Knowledge Base. The reference is ambiguous and is not guessed at.")
        obj_id, resolution = hits[0], f"resolved by name from {answer_text!r}"

    if obj_id not in valid_ids:
        return (None, evidence, reasoning, None, "failure", "invalid_reference",
                f"Phi-2 selected Object {obj_id}, which does not exist in the Visual "
                f"Knowledge Base (valid IDs: {sorted(valid_ids)}).")

    return obj_id, evidence, reasoning, resolution, "success", "selected", None


# English comparative morphology, not a domain vocabulary: superlative "-est"
# endings plus the handful of irregular comparative function words. It never
# looks at what is being compared -- only whether the task asks for a
# comparison at all, so that a comparison made over a single perceived
# candidate can be reported as perception-limited.
COMPARATIVE_WORDS = {"most", "least", "more", "less", "fewer", "cheaper", "dearer",
                     "lower", "higher", "larger", "smaller", "better", "worse", "best", "worst"}


# Granular internal result classes. The professor-facing summary collapses
# these to SUCCESS / LIMITED / FAIL, but the JSON keeps the distinction.
FAILURE_CLASSES = {
    "empty_knowledge_base": "perception_failure",
    "prompt_exceeds_context": "reasoning_module_capacity_failure",
    "declined_none": "reasoning_declined",
    "unparseable": "parsing_failure",
    "invalid_reference": "invalid_reference",
}


def is_comparative_task(question):
    for token in normalize(question).split():
        if (len(token) >= 6 and token.endswith("est")
                and token not in NON_SUPERLATIVE_EST):
            return True, token
        if token in COMPARATIVE_WORDS:
            return True, token
    return False, None


def verify_evidence(evidence, entry):
    """Structural check only: does the quoted phrase actually occur in that
    object's record? This asks whether Phi-2 quoted the knowledge base, not
    whether the quote supports the task."""
    phrase = normalize(evidence)
    if not phrase or phrase in {"none", "n a"}:
        return False, "Phi-2 quoted no evidence phrase."
    # Both serialisations: Phi-2 was shown the compact one, and every string in
    # it is copied verbatim from the full record, so a quote from either counts.
    record = normalize(render_entry(entry) + " " + render_entry_for_phi2(entry))
    if phrase in record:
        return True, "Quoted phrase occurs literally in the selected object's record."
    return False, (f"Quoted phrase {evidence!r} does not occur in Object {entry['id']}'s "
                   f"record; the selection is not grounded in the knowledge base text.")


def section_4_pipeline_b_with_phi2(vkb, vkb_text, question):
    header("SECTION 4 - FLORENCE + PHI-2")

    # The compact view is derived from the SAME knowledge base, deterministically,
    # before the question is read. The full VKB is what Section 1D printed and
    # what the JSON stores; this only changes how it is serialised for a model
    # with a 2048-token context.
    phi2_view = render_vkb_for_phi2(vkb)
    print("\nVisual Knowledge Base (compact reasoning view; the full record is in "
          "Section 1D):\n")
    print(phi2_view if phi2_view else "  (empty)")
    print(f"\nQuestion:\n\"{question}\"")

    base = {"visual_kb": vkb_text, "phi2_reasoning_view": phi2_view, "phi2_enabled": True,
            "phi2_prompt": None, "phi2_raw_output": None, "answer_object": None,
            "answer_text": None, "evidence": None, "evidence_verified": None,
            "reasoning": None, "id_resolution": None, "prompt_tokens": None,
            "full_vkb_tokens": None, "phi2_view_tokens": None, "tokens_saved": None}

    if not vkb:
        reason = ("Florence perception produced no objects, so Phi-2 was given no "
                  "evidence to reason over.")
        print(f"\nResult:\nNO TASK-LEVEL ANSWER\n\nReason:\n{reason}")
        return {**base, "status": "failure", "outcome": "empty_knowledge_base",
                "result_class": "perception_failure",
                "failure_reason": reason}

    prompt = f"{PHI2_INSTRUCTION}{phi2_view}\n\nTask: {question}\nAnswer:"
    llm = get_llm()
    n_prompt = len(llm.tokenize(prompt.encode("utf-8")))
    full_tokens = len(llm.tokenize(vkb_text.encode("utf-8")))
    view_tokens = len(llm.tokenize(phi2_view.encode("utf-8")))
    base = {**base, "full_vkb_tokens": full_tokens, "phi2_view_tokens": view_tokens,
            "tokens_saved": full_tokens - view_tokens}

    print(f"\nSerialization: full Visual Knowledge Base {full_tokens} tokens -> "
          f"compact reasoning view {view_tokens} tokens "
          f"({full_tokens - view_tokens} saved)")

    budget = llm.n_ctx() - n_prompt - 8
    if budget < 32:
        reason = (f"Even the compact reasoning view leaves a {n_prompt}-token prompt, which "
                  f"does not leave room for an answer inside phi-2's {llm.n_ctx()}-token "
                  f"context. No answer was requested, and the context was not enlarged.")
        print(f"\nResult:\nNO TASK-LEVEL ANSWER\n\nReason:\n{reason}")
        return {**base, "phi2_prompt": prompt, "prompt_tokens": n_prompt,
                "status": "failure", "outcome": "prompt_exceeds_context",
                "result_class": "reasoning_module_capacity_failure",
                "failure_reason": reason}

    with quiet_c_stderr():
        out = llm(prompt, max_tokens=min(200, budget), temperature=0.0,
                  stop=["\n\n", "Instruct:", "Objects:", "Task:"])
    raw = ("Answer:" + out["choices"][0]["text"]).strip()

    print(f"Phi-2 prompt: {n_prompt} tokens of a {llm.n_ctx()}-token context")
    print("\nPhi-2 raw output:")
    print(raw)

    obj_id, evidence, reasoning, resolution, status, outcome, failure_reason = \
        parse_phi2_answer(raw, vkb)

    if status != "success":
        print("\nResult:\nNO TASK-LEVEL ANSWER")
        print(f"\nReason:\n{failure_reason}")
        return {**base, "phi2_prompt": prompt, "prompt_tokens": n_prompt,
                "phi2_raw_output": raw, "evidence": evidence or None,
                "reasoning": reasoning or None, "status": "failure",
                "outcome": outcome, "result_class": FAILURE_CLASSES.get(outcome, outcome),
                "failure_reason": failure_reason}

    entry = next(e for e in vkb if e["id"] == obj_id)
    verified, verification_note = verify_evidence(evidence, entry)
    answer_text = entry["category"] + (f" - {entry['ocr']}" if entry["ocr"] else "")

    # Structural, not semantic: a superlative task answered over a single
    # perceived candidate had nothing to compare against, whatever the reply
    # asserts. This checks whether a comparison was POSSIBLE, never whether
    # the chosen object is the right one.
    comparative, comparative_word = is_comparative_task(question)
    comparison_limited = comparative and len(vkb) <= 1

    limits = []
    if not verified:
        limits.append("the evidence phrase was blank or absent from the selected record")
    if comparison_limited:
        limits.append(f"the task is comparative ({comparative_word!r}) but the knowledge base "
                      f"holds a single candidate object, so no comparison was possible")

    if not limits:
        result_class = "success_grounded"
    elif comparison_limited:
        result_class = "perception_limited"
    else:
        result_class = "selection_unverified"

    print(f"\nSelected Object:\nObject {obj_id} - {answer_text}")
    print(f"  (object ID {resolution})")
    print(f"\nEvidence quoted by Phi-2:\n{evidence if evidence else '(none)'}")
    print(f"  verified against the knowledge base: {verified} -- {verification_note}")
    print(f"\nReason:\n{reasoning if reasoning else '(Phi-2 gave no reasoning line)'}")
    if limits:
        print("\nResult:\nSELECTED OBJECT, BUT THE CLAIM IS NOT FULLY SUPPORTED")
        for limit in limits:
            print(f"  - {limit}")

    return {**base, "phi2_prompt": prompt, "prompt_tokens": n_prompt, "phi2_raw_output": raw,
            "answer_object": obj_id, "answer_text": answer_text, "evidence": evidence or None,
            "evidence_verified": verified, "evidence_verification_note": verification_note,
            "reasoning": reasoning or None, "id_resolution": resolution,
            "comparative_task": comparative, "comparative_term": comparative_word,
            "comparison_evidence_limited": comparison_limited, "limitations": limits,
            "result_class": result_class,
            "status": "success" if result_class == "success_grounded" else "limited",
            "outcome": outcome, "failure_reason": None}


# ---------------------------------------------------------------------------
# SECTION 5 -- comparison and failure analysis. Reports what the three runs
# produced and which mechanism produced it. It never asserts that a selection
# was correct: that needs ground truth, which inference never sees.
# ---------------------------------------------------------------------------

def analyse_failure_modes(vkb, candidates, consolidation, with_phi2, image_size):
    frame = float(image_size[0] * image_size[1]) or 1.0
    tops = [c for c in candidates if c["status"] == "top_level"]

    if not vkb:
        perception = "no_objects"
    elif len(tops) == 1 and box_area(tops[0]["box"]) / frame >= CONTEXT_AREA_FRACTION:
        perception = "degenerate_scene_region"
    elif not any(e["evidence"]["ocr"] or e["evidence"]["crop_caption"]
                 or e["evidence"]["dense_region_caption"] for e in vkb):
        perception = "objects_without_evidence"
    else:
        perception = "objects_with_evidence"

    uncertain = sum(1 for c in tops
                    if "unresolved_overlap" in c["decision_evidence"]
                    or c["decision_evidence"].get("nesting", {}).get("decision", "").startswith("ambiguous"))

    outcome = with_phi2.get("outcome")
    result_class = with_phi2.get("result_class")
    recall = consolidation["proposal_recall"]
    if perception in ("no_objects", "degenerate_scene_region", "objects_without_evidence"):
        category = "perception_failure"
    elif result_class in ("parsing_failure", "invalid_reference"):
        category = "reference_or_parsing_failure"
    elif result_class == "reasoning_module_capacity_failure":
        category = "reasoning_module_capacity_failure"
    elif result_class == "reasoning_declined":
        category = "reasoning_declined"
    elif result_class == "perception_limited":
        category = "perception_limited_selection"
    elif result_class == "selection_unverified":
        category = "reasoning_selection_unverified"
    elif result_class == "success_grounded":
        category = "reasoning_selection_grounded"
    else:
        category = "unclassified"

    return {
        "perception_status": perception,
        "proposal_counts": consolidation["proposal_counts"],
        "proposal_recall_warning": recall["warning"],
        "proposal_recall_detail": recall,
        "consolidation_uncertainties": uncertain,
        "unattributed_text_spans": len(consolidation["unattributed_text"]),
        "suppressed_regions": len(consolidation["nested_or_suppressed_regions"]),
        "reasoning_outcome": outcome,
        "result_class": result_class,
        "evidence_verified": with_phi2.get("evidence_verified"),
        "comparison_evidence_limited": with_phi2.get("comparison_evidence_limited"),
        "category": category,
        "manual_audit_required": category.startswith("reasoning") or category.startswith("perception_limited"),
        "note": ("Categories describe the mechanism that produced the result. Whether a "
                 "selection is CORRECT, and whether a consolidation decision was right, "
                 "require comparison against ground truth outside this script."),
    }


def section_5_comparison(direct, without_phi2, with_phi2, failure_analysis):
    header("SECTION 5 - COMPARISON")

    def verdict(result):
        return {"success": "SUCCESS", "limited": "LIMITED"}.get(result["status"], "FAIL")

    print(f"\nDirect Florence:\n{verdict(direct)}")
    print(f"\nWithout Phi-2:\n{verdict(without_phi2)}")
    print(f"\nWith Phi-2:\n{verdict(with_phi2)}")

    reasons = with_phi2.get("limitations") or (
        [with_phi2["failure_reason"]] if with_phi2.get("failure_reason") else [])
    if reasons:
        print(f"\nReason:\n" + "\n".join(f"  {r}" for r in reasons))

    same_kb = without_phi2["visual_kb"] == with_phi2["visual_kb"]
    print(f"\nShared Visual Knowledge Base:\n{same_kb}")
    if with_phi2.get("full_vkb_tokens") is not None:
        print(f"\nSerialization sent to Phi-2:\n"
              f"  full VKB {with_phi2['full_vkb_tokens']} tokens -> "
              f"compact view {with_phi2['phi2_view_tokens']} tokens "
              f"({with_phi2['tokens_saved']} saved)")

    print(f"\nFailure analysis:")
    print(f"  perception: {failure_analysis['perception_status']}")
    print(f"  proposals: {failure_analysis['proposal_counts']}")
    print(f"  proposal recall warning: {failure_analysis['proposal_recall_warning']}")
    print(f"  consolidation uncertainties: {failure_analysis['consolidation_uncertainties']}")
    print(f"  reasoning outcome: {failure_analysis['reasoning_outcome']}")
    print(f"  result class: {failure_analysis['result_class']}")
    print(f"  category: {failure_analysis['category']}")
    if failure_analysis["manual_audit_required"]:
        print("  correctness of the selection is NOT decided here -- manual audit required")

    return {
        "direct_florence": verdict(direct),
        "without_phi2": verdict(without_phi2),
        "with_phi2": verdict(with_phi2),
        "with_phi2_result_class": with_phi2.get("result_class"),
        "with_phi2_reasons": reasons,
        "shared_visual_kb": same_kb,
        "full_vkb_tokens": with_phi2.get("full_vkb_tokens"),
        "phi2_view_tokens": with_phi2.get("phi2_view_tokens"),
        "tokens_saved": with_phi2.get("tokens_saved"),
        "failure_analysis": failure_analysis,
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

    # Florence runs once. Consolidation runs once, without ever seeing the
    # question. The VKB is built once. Both pipelines below receive this same
    # `vkb_text` string -- neither can re-run perception or alter it.
    raw_perception, consolidation, candidates, vkb, vkb_text = section_1_perception(
        model, processor, device, image)

    direct = section_2_direct_florence(model, processor, device, image, question, vkb)
    without_phi2 = section_3_pipeline_a_without_phi2(vkb, vkb_text, question)
    with_phi2 = section_4_pipeline_b_with_phi2(vkb, vkb_text, question)
    failure_analysis = analyse_failure_modes(
        vkb, candidates, consolidation, with_phi2, (image.width, image.height))
    comparison = section_5_comparison(direct, without_phi2, with_phi2, failure_analysis)

    out_path = ROOT / "results" / f"{image_path.stem}_full_analysis.json"
    out_path.write_text(json.dumps({
        "image": str(image_path),
        "image_size": [image.width, image.height],
        "question": question,
        "raw_florence_perception": raw_perception,
        "object_consolidation": consolidation,
        "visual_knowledge_base": {"entries": vkb, "text": vkb_text},
        "phi2_reasoning_view": with_phi2.get("phi2_reasoning_view"),
        "serialization": {
            "full_vkb_tokens": with_phi2.get("full_vkb_tokens"),
            "phi2_view_tokens": with_phi2.get("phi2_view_tokens"),
            "tokens_saved": with_phi2.get("tokens_saved"),
            "note": ("The compact view is derived from the same Visual Knowledge Base, "
                     "deterministically and before the question is read. No object is "
                     "removed and no OCR is altered."),
        },
        "direct_florence": direct,
        "without_phi2": without_phi2,
        "with_phi2": with_phi2,
        "comparison": comparison,
    }, indent=2, default=str))
    print(f"\nSaved full results to {out_path}")

    # Release phi-2 while the interpreter is still healthy; letting it be
    # collected at shutdown races module teardown and raises a noisy TypeError.
    global _LLM
    _LLM = None


if __name__ == "__main__":
    main()
