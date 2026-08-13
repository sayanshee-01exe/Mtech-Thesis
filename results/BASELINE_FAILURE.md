# Baseline Failure Demonstration: Florence-2-base on a Compound Reasoning Query

## Task
Given `data/images/bottles_5drinks.png` — five bottles on a table, each with a visible
price tag: **Coca-Cola $2.10**, **Sprite $1.95**, **Evian Mineral Water $2.39**,
**Fanta Orange $2.05**, and an **Empty Bottle $0.00** — answer:

> "Suggest the cheapest drink that can quench my thirst."

**Ground truth**: Evian Mineral Water. Reasoning requires two steps: (1) filter out the
empty bottle (no liquid) and the sugary/caffeinated sodas as not genuine thirst-quenchers,
leaving only Evian; (2) among that filtered set, pick cheapest — trivial once filtered,
since Evian is the sole candidate. Critically, Evian is **not** the global cheapest bottle
($2.39 vs Sprite's $1.95) — a correct answer is only possible if semantic filtering happens
*before* price comparison, not by taking the arithmetic minimum over all detected prices.

Script: `scripts/florence2_baseline_demo.py`. Full raw output:
`results/florence2_baseline_output.json`. Model run locally, greedy/beam search
(`num_beams=3`), no sampling, on Apple MPS.

## Result: Florence-2-base cannot perform this task, in any mode it supports

### 1. Free-form question (the actual task, as a user would type it)
Florence-2-base has no open-ended instruction-following / VQA mode — its processor only
recognizes a fixed set of task tokens (`<OCR>`, `<CAPTION>`, `<OD>`, ...); anything else is
passed through unmodified as a raw decoder prompt (confirmed by reading
`processing_florence2.py::_construct_prompts`). Result:

```
</s><s>cheapest drink that can quench my thirst<loc_198><loc_231><loc_299><loc_858></s>
```

It echoed a fragment of its own input and emitted a hallucinated bounding box. It silently
treated the sentence as a localization/grounding query — there is no answer, no bottle
identified, no price, no reasoning. **This is not "a wrong answer" — the model has no
mechanism to attempt this kind of question at all.**

**The bounding box it did emit also grounds the wrong object.** Decoding `<loc_198><loc_231>
<loc_299><loc_858>` with Florence-2's own quantization scheme (1000 bins, confirmed from
`BoxQuantizer.dequantize` in `processing_florence2.py`) against the image's actual size
(2816×1536) gives pixel box **[559.0, 355.6, 843.4, 1318.7]**. Evian's real bbox (per
`data/annotations/ground_truth.json`, from Florence-2's own `<OD>` detection) is
**[1268.6, 395.5, 1550.2, 1320.2]** — IoU with the produced box is **0.000**, no overlap
at all. Instead, the produced box is essentially identical to the **Coca-Cola** bottle's
detected box ([561.8, 358.7, 840.6, 1317.1]) — the leftmost bottle in the image. The model
didn't attempt to ground "the cheapest thirst-quenching drink"; it defaulted to grounding
whatever is spatially first/salient, entirely independent of the question's semantics.
This is asserted as an automated regression check in
`tests/test_florence2_baseline_fails.py` (IoU-with-correct-bbox < 0.3).

### 2. `<OCR>` — what the model CAN perceive
```
SpriteSpriteCoca-ColaevianNatural Mineral WaterCOCOA-COLASPRITEEVIANFANTAEMPTY
$2.10$1.95MINERAL WATERFANTRYBOTTLE$0.00COMPETITION,$3.99$2,09$0,00Compressed,
Compressed.CompressedCompressed Compressed Compound Compressed Compound Compound...
[repeats "Compound/compound" ~150 more times]
```
Some real fragments are recovered (Sprite, Coca-Cola, evian, $2.10, $1.95, $0.00), proving
the visual information *is* legible. But: it also **fabricates prices that don't exist in
the image** ($3.99, $2,09), there is no structure linking any price to any specific bottle,
and the output degenerates into a repetition-loop hallucination. Unusable as-is for any
downstream comparison.

### 2b. Does per-object cropping fix `<OCR>`? (partially)
Script: `scripts/ocr_per_object.py`. Raw output: `results/ocr_per_object.json`.

Whole-image `<OCR>` above has no notion of "object" at all — one flat string, no way to
tell which price belongs to which bottle. As a contrast experiment, each bottle was
cropped to its own bounding box first (bboxes from `data/annotations/ground_truth.json`,
themselves derived from Florence-2's own `<OD>` output — no external knowledge used), and
`<OCR>` was run once per crop, with `repetition_penalty=1.3` / `no_repeat_ngram_size=3` to
suppress the degeneration loop documented above. This produces genuine per-object
structure — the kind of `{Object_i: <T1..Tk>}` shape the KB in `sprints/v1/PRD.md` needs:

```json
{
  "Coca-Cola":           "Coca-Cola COCA-COLAS $2.10 COMPOSITION: Carbonated Water, Sugar, Caramel Color, Phosphoric Acid, Natural Flavors, Caffeine.",
  "Sprite":              "Sprite $1.92 SPRITE $1,95 COMPOSITION: Carbonated Water, High Fructose Corn Syrup, Citric Acid, Natural Flavors, Sodium Citrate.",
  "Evian Mineral Water": "evian Natural Mineral Water EVIAN Mineral Water $2.39 COMPOSITION: Calcium 80, Magnesium 26, Sodium 6.5, Silica 15, pH 7.2, Source: Cachat Spring, Evian-les-Bains.",
  "Fanta Orange":        "FANTA FAN ORANGE $2.05 COMPOSITION: Carbonated Water, Sugar, Orange Juice, from Sugar, Concentrate (5%), Citrus, Cold, Flavour, Sunset, Yellow, Potassium Sorbate.",
  "Empty Bottle":        "Meparle.deNER TOUCH-Rose 100% Very 100 EMPTY BOTTLE $0.00 COMPOSITION: Previously: Lemonade. (Empty, Unwashed). Net 330ml."
}
```
(Dict keys are ground-truth names, used here only for readability; each value is
Florence-2's own unaided output for that crop.)

**Real improvement**: structure is now correct (5 distinct entries, correctly matched to
their objects) and the repetition-loop hallucination is gone — genuinely correct on
Coca-Cola and Evian (prices and full composition lists match exactly).

**Still not reliable, though** — 3 of 5 crops contain fabricated fragments even with
cropping:
- **Sprite**: emits both `$1.92` (fabricated) and `$1,95` (real; actual price is $1.95) in
  the same string, with no way to tell which is which without ground truth.
- **Fanta**: composition is garbled — inserts a phantom `"from Sugar,"` and mangles
  "Citric Acid, Flavorings" into `"Citrus, Cold, Flavour"`.
- **Empty Bottle**: prefixed with `"Meparle.deNER TOUCH-Rose 100% Very 100"` — pure
  hallucination with no source anywhere in the image, before the correct text kicks in.

**Conclusion for this sub-experiment**: cropping-by-bbox fixes the *structural* problem
(this is exactly why Stage 1 must detect objects before OCR-ing them, never OCR the whole
image at once) but does **not** eliminate hallucination on its own. A downstream
verification/consistency step is still required before any extracted fact (especially
price) can be trusted — confirming the pipeline needs more than a prompting fix at Stage 1.

### 3. `<MORE_DETAILED_CAPTION>` — free scene description
```
The image shows four bottles of soda on a wooden table in a kitchen. ... On the left,
there is a Coca-Cola bottle ... Next to it, there are two bottles of Sprite, one with a
green cap and the other with a blue cap. In the center, there appears to be an Evian
bottle with an orange label and a tag attached to it. ...
```
Miscounts the bottles (says four; there are five — the empty bottle is dropped). Misreads
the Fanta bottle as a second "Sprite." Binds the wrong attributes to the wrong objects: the
orange label belongs to Fanta, not Evian; the gift tag is on the Empty Bottle, not Evian.
No price is mentioned at all, and no notion of "thirst-quenching" is even attempted.

### 4. `<OD>` — object detection
Correctly finds all 5 bottle bounding boxes, but every one is labeled generically as
`"bottle"` — no brand, no price, no way to distinguish Coca-Cola from Evian from the empty
bottle. Geometry without identity.

### 5. `<DENSE_REGION_CAPTION>` — per-region captions
```
'Sprite Evian mineral water bottle'      (conflates two distinct bottles into one label)
'Evian Mineral Water bottle'
'Fanta Orange soda bottle with price tag'
'empty glass bottle with empty label on wooden table'
'Coca-Cola bottle with $10.10 Compression Concentrate'   (fabricated: actual price is $2.10)
```

## Conclusion
Across all five modes Florence-2-base supports, it never produces the compound reasoning
needed: **identify all bottles → read/associate a price with each → apply a semantic
filter for "genuinely quenches thirst" (excluding empty + sugary drinks) → select the
minimum price within that filtered set → localize that specific object.** It either has no
mechanism to attempt the question (free-form case), or — even when using its native
OCR/captioning/detection abilities — hallucinates counts, mislabels objects, conflates
distinct bottles, and fabricates price digits that do not appear in the image. When it does
emit a bounding box, that box grounds the wrong object entirely (IoU 0.000 with the correct
answer), showing that grounding and reasoning are not connected inside the model — it can
localize *a* bottle, just not *the* bottle the question is actually about. There is no
reasoning stage anywhere in the model; it is a perception model, not a decision-making one.

Cropping by bbox before OCR-ing (§2b) fixes the *structural* problem — real per-object
entries instead of one blob — but even then, 3 of 5 objects still contained fabricated
text. Better prompting/invocation reduces but does not eliminate hallucination; a
verification step over the extracted facts is still required.

This motivates the two hard constraints on the pipeline in `sprints/v1/PRD.md`: (1) no
external knowledge anywhere — every fact must come from what the VLM perceives in the
image itself, since Florence-2 already shows it will fabricate facts (prices, attribute
bindings) rather than admit it doesn't know; and (2) the final answer must carry a bounding
box forward from Stage 1's own detection of the *selected* object, never re-generated at
answer time — since asking the model to ground correctly in the same breath as reasoning
is exactly what produces the wrong-object grounding seen above. Perception (VLM) and
reasoning (LLM/SLM over a structured per-object knowledge base) need to be separated into
distinct stages, because Florence-2-base cannot do both in one shot.
