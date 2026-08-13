# Sprint v1 — Tasks

## Status: Not Started

- [ ] Task 1: Project setup — repo structure + model loading sanity check (P0)
  - Acceptance: `src/`, `data/images/`, `data/annotations/`, `data/kb_cache/` exist; a smoke-test script loads Florence-2-base and phi_2 from local paths and runs one forward pass each without error
  - Files: `src/models/__init__.py`, `src/models/vlm.py`, `src/models/slm.py`, `requirements.txt`, `scripts/smoke_test.py`

- [ ] Task 2: Curate test image set + ground-truth annotations (P0)
  - Acceptance: 6-10 images saved to `data/images/`, each showing 2+ bottles with varied fluids/labels (some with visible price tags, some without, at least one empty bottle); `data/annotations/ground_truth.json` maps each image_id → query → expected object name AND expected bounding box (`[x_min, y_min, x_max, y_max]` in absolute pixel coords, plus `image_size`), all bboxes grounded in the actual image (e.g. via the VLM's own detector output, identity-verified by direct visual inspection) — never hand-guessed coordinates
  - Files: `data/images/*.jpg`, `data/annotations/ground_truth.json`

- [ ] Task 3: Stage 1 — VLM object extraction module (P0)
  - Acceptance: Given an image path, `extract_objects()` returns a list of raw objects, each with bbox, region caption, and OCR'd text (if any), using Florence-2-base only (no external captioning/knowledge); runs successfully on all Task 2 images; every returned object carries its bbox unchanged for use by all downstream stages
  - Files: `src/pipeline/stage1_extract.py`

- [ ] Task 4: Stage 2 — affordance tagging KB builder (P0)
  - Acceptance: Given Stage 1 output, `build_kb()` prompts phi_2 to assign task/verb affordance tags (e.g. "thirst-quenching", "drinkable", "sugary") to each object using ONLY the caption/OCR text Stage 1 extracted (no brand/world knowledge), producing `{Object_i: <T1..Tk>, bbox}`; result is cached to `data/kb_cache/<image_id>.json` matching the extended `sokb_cache.json` schema, with bbox preserved from Stage 1
  - Files: `src/pipeline/stage2_kb_builder.py`, updated `data/kb_cache/`

- [ ] Task 5: Price attribute resolver — OCR only (P0)
  - Acceptance: For each object in the KB, `resolve_price()` uses OCR'd price text if present; if no price tag is legible for an object, `price` is set to `null` (excluded from later cheapest-comparison) — no LLM/estimate/external fallback exists anywhere in this function; price source is always `"ocr"` or absent
  - Files: `src/pipeline/price_resolver.py`

- [ ] Task 6: Stage 3 — verb-based candidate filter (P0)
  - Acceptance: Given a KB and a query string, `filter_candidates()` extracts the verb, prompts phi_2 to select the subset of objects whose tags (from Stage 2, image-derived only) satisfy it, and returns the filtered object list with bboxes preserved (e.g. `<O3, O7>`); handles the case of zero matches gracefully
  - Files: `src/pipeline/stage3_filter.py`

- [ ] Task 7: Stage 4 — cheapest-candidate selector (P0)
  - Acceptance: Given filtered candidates, `select_best()` picks the lowest-priced object among those with a non-null price and returns the final answer as `(object_identity, bbox)` — the bbox is the one carried from Stage 1's detection of that exact object, never re-generated — plus a short reasoning trace (which objects were compared, prices used)
  - Files: `src/pipeline/stage4_select.py`

- [ ] Task 8: End-to-end pipeline script (P0)
  - Acceptance: `run_pipeline(image_path, query)` chains Stages 1-4 (reusing cache when available) and returns `{"answer": object_name, "bbox": [...], "trace": [...]}` for one image+query; printed output includes the bbox
  - Files: `src/pipeline/run.py`

- [ ] Task 9: Batch evaluation harness (P0)
  - Acceptance: `scripts/evaluate.py` runs `run_pipeline()` over every image/query pair in `ground_truth.json`, compares both the answer identity AND bbox IoU against ground truth (report IoU per item, count a bbox "correct" above a fixed threshold e.g. 0.5), and writes per-item results plus overall identity-accuracy and mean-IoU to `results/eval_results.json`
  - Files: `scripts/evaluate.py`, `results/eval_results.json`

- [ ] Task 10: Results summary for thesis writeup (P1)
  - Acceptance: `results/SUMMARY.md` reports overall accuracy, a breakdown of failures by pipeline stage (which stage caused each wrong answer), and 2-3 example traces (1 correct, 1 incorrect)
  - Files: `results/SUMMARY.md`
