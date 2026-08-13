# Sprint v1 — PRD: Verb-Conditioned Scene Object Knowledge Base (SOKB) for Constrained Visual Reasoning

## Overview
Given an image containing multiple bottles/containers with different fluids (soda, water, empty, etc.), the system builds a per-object knowledge base of task/verb affordance tags (e.g. "thirst-quenching", "drinkable", "heat_resistant") using a VLM. A natural-language query containing a verb (e.g. "quench my thirst") is used to filter the KB down to candidate objects whose tags match the verb's affordance, and a small language model (SLM) then selects the best candidate among the filtered set using a secondary attribute (e.g. cheapest price). This sprint builds and evaluates that pipeline over a small multi-image test set, extending the existing `sokb_cache.json` pattern from scene-level to object-level.

## Hard Constraints
- **No external knowledge sources, anywhere in the pipeline.** Every fact used to answer a query (object identity, price, composition, affordance tags) must be derived from what the VLM perceives in the input image itself (detection, region captioning, OCR) — never from a model's world/brand knowledge, a lookup table, or an estimate. If a price is not legible/present in the image, that object has no price and is excluded from price-based selection rather than being estimated.
- **The final answer must be grounded with a bounding box.** The pipeline's output is not just an object name — it is `(object identity, bounding box)`, where the bounding box localizes the selected object in the input image and must be consistent with the query's semantics. This bbox is carried through from Stage 1's detection output (the one thing a VLM detector *is* reliable at) via the KB and filtering stages — it is never independently re-generated at answer time, since that is precisely the failure mode observed in the Florence-2-base baseline (see `results/BASELINE_FAILURE.md`): asked to both reason and localize in one shot, it defaulted to grounding the leftmost bottle regardless of the question.

## Goals
- Given an image, automatically build a per-object KB of the form `{Object_i: <T1, ..., Tk>}` where tags are task/verb affordances (not just visual attributes), each object carrying its detected bounding box.
- Given a query with a verb (e.g. "quench"), filter the KB to the subset of objects whose affordance tags satisfy that verb.
- From the filtered candidates, select one final answer using an attribute-based tiebreaker (cheapest price), resolved **only** from an in-image price tag (OCR) — objects without a legible price are excluded from this comparison, never estimated.
- Return the final answer as `(object identity, bounding box)`, with the bounding box carried from Stage 1's own detection of that object.
- Cache built KBs per image (extending `sokb_cache.json`) so re-querying the same image doesn't rebuild the KB.
- Run the full pipeline over a small hand-curated multi-image test set and report accuracy (both correct identity and bbox IoU against ground truth) against manually annotated ground-truth answers.

## User Stories
- As the thesis author, I want to feed an image + a verb-based query and get a single justified answer, so I can demonstrate that VLM-only reasoning is insufficient and structured KB + SLM filtering improves correctness.
- As the thesis author, I want each pipeline stage's intermediate output (raw objects, tags, filtered candidates, final pick) logged, so I can inspect and debug failures per stage.
- As the thesis author, I want to run the pipeline over several test images in one batch and get an accuracy report, so I have evaluation numbers for the thesis writeup.
- As the thesis author, I want KBs cached to disk, so repeated experiments on the same image don't re-run the VLM unnecessarily.

## Technical Architecture

**Stack**: Python, local Florence-2-base (VLM: detection/region-captioning + OCR), local phi_2 (SLM: affordance tagging + filtering + final selection), file-based JSON cache (extends `sokb_cache.json`).

```
                         ┌─────────────────────┐
  input image ─────────▶ │ Stage 1: Florence-2  │
                         │ object detection +   │
                         │ region captions + OCR│
                         └─────────┬────────────┘
                                   │ raw objects (caption, bbox, OCR text)
                                   │ -- bbox is carried unchanged from here on --
                                   ▼
                         ┌─────────────────────┐
                         │ Stage 2: phi_2       │
                         │ affordance tagging   │──▶ per-object KB cache
                         │ (+ price resolution: │    (data/kb_cache/<image_id>.json)
                         │  OCR price ONLY;     │    { Obj_i : <T1..Tk>, price|null, bbox }
                         │  no price = excluded, │
                         │  never estimated)     │
                         └─────────┬────────────┘
                                   │ { Obj_i : <T1..Tk>, price, bbox }
  query (verb) ─────────▶┌─────────────────────┐
                         │ Stage 3: phi_2       │
                         │ verb → tag filter     │──▶ filtered candidates <O3, O7> (with bbox)
                         └─────────┬────────────┘
                                   ▼
                         ┌─────────────────────┐
                         │ Stage 4: phi_2       │
                         │ attribute selection   │──▶ final answer: (object identity, bbox)
                         │ (cheapest, among      │    + reasoning trace
                         │  priced candidates)   │
                         └─────────────────────┘
```

Data flow: image → Stage 1 (once per image, cached) → Stage 2 (once per image, cached, produces/extends the KB) → [query arrives] → Stage 3 (per query) → Stage 4 (per query) → final answer `(identity, bbox)` + trace logged for evaluation. No stage queries an external knowledge source or a model's parametric world knowledge for facts about the specific objects in the image — phi_2 is only ever used to *reason over* facts Stage 1 already extracted from the pixels, never to supply missing facts (e.g. it must not be asked "what does a Coca-Cola bottle cost").

Note: Stages 2–4 all use phi_2 as the working assumption for this sprint; the evaluation harness (Task 9) is explicitly designed to reveal whether phi_2 alone is accurate enough at each stage, so a stage can be swapped for a larger LLM in a later sprint if accuracy is too low.

## Out of Scope (v2+)
- Real-time/interactive UI (Gradio/Streamlit) — this sprint is a batch evaluation harness only.
- Swapping in a larger LLM for any stage — deferred until v1 evaluation shows where phi_2 underperforms.
- Handling ambiguous/ill-formed queries or verbs with no matching affordance tags.
- Multi-object interaction reasoning (e.g. combining two objects to satisfy a query).
- Robustness to noisy/real-world photos (lighting, occlusion) — test set is curated to be reasonably clean.
- Any form of price estimation, external price lookup, or brand/world-knowledge injection — objects without a legible in-image price tag are simply excluded from cheapest-selection, permanently out of scope per the Hard Constraints above (not just deferred).

## Dependencies
- Local `Florence-2-base/` and `phi_2/` model weights already present in the project directory.
- A small curated set of test images (bottles with varied fluids/labels/price tags) — created in Task 2, since none currently exist in the repo.
- Existing `sokb_cache.json` file/schema, which this sprint extends from scene-level to per-object, per-image caching.
