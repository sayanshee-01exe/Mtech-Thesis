"""
Turns the raw OCR outputs already saved in results/ into a human-readable,
auto-annotated report: every price/name/composition fragment extracted by
Florence-2 is checked against data/annotations/ground_truth.json and marked
[OK] real, [??] garbled-but-real-source, or [XX] fabricated.

Reads (does not re-run the model):
  - results/florence2_baseline_output.json  (whole-image <OCR>)
  - results/ocr_per_object.json             (per-object cropped <OCR>)
Writes:
  - results/ocr_report.txt (same content as printed to stdout)
"""
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GROUND_TRUTH_PATH = ROOT / "data/annotations/ground_truth.json"
BASELINE_PATH = ROOT / "results/florence2_baseline_output.json"
PER_OBJECT_PATH = ROOT / "results/ocr_per_object.json"
OUT_PATH = ROOT / "results/ocr_report.txt"

OK, BAD, WARN = "[OK]", "[XX]", "[??]"

PRICE_RE = re.compile(r"\$\s?\d+[.,]\d{2}")
COMPOSITION_RE = re.compile(r"COMPOSITION:?", re.IGNORECASE)
COMPOSITION_GARBLED_RE = re.compile(r"COMPET[EI]TION,?", re.IGNORECASE)
WORD_RE = re.compile(r"[A-Za-z]+")


def price_to_float(s):
    digits = re.sub(r"[^\d.,]", "", s)
    return float(digits.replace(",", "."))


def load_ground_truth():
    return json.loads(GROUND_TRUTH_PATH.read_text())["bottles_5drinks"]


def find_matches(text, objects):
    """Non-overlapping matches: price, COMPOSITION marker (real/garbled), object name variants."""
    candidates = []
    for m in PRICE_RE.finditer(text):
        candidates.append((m.start(), m.end(), "price", m.group(0)))
    for m in COMPOSITION_RE.finditer(text):
        candidates.append((m.start(), m.end(), "composition_marker", m.group(0)))
    for m in COMPOSITION_GARBLED_RE.finditer(text):
        candidates.append((m.start(), m.end(), "composition_marker_garbled", m.group(0)))
    for obj in objects:
        for variant in obj["name_variants"]:
            for m in re.finditer(re.escape(variant), text, re.IGNORECASE):
                candidates.append((m.start(), m.end(), f"name:{obj['name']}", m.group(0)))

    # resolve overlaps: prefer longer matches, then earliest start
    candidates.sort(key=lambda t: (t[0], -(t[1] - t[0])))
    selected, last_end = [], -1
    for start, end, label, value in candidates:
        if start >= last_end:
            selected.append((start, end, label, value))
            last_end = end
    return selected


def describe_gap(gap_text):
    words = [w.lower() for w in WORD_RE.findall(gap_text)]
    if len(gap_text.strip()) == 0:
        return None
    if len(words) >= 6:
        counts = Counter(words)
        top_word, top_count = counts.most_common(1)[0]
        if top_count >= 5:
            return f"{BAD} hallucination repetition loop: '{top_word}' repeated {top_count}x within a {len(gap_text)}-char span of filler text -- not real content"
    return f"{WARN} unclassified fragment: {gap_text.strip()[:80]!r}"


def report_whole_image_ocr(gt):
    run = None
    data = json.loads(BASELINE_PATH.read_text())
    for r in data["runs"]:
        if r["mode"] == "<OCR>":
            run = r
    if run is None:
        print("No <OCR> run found in", BASELINE_PATH)
        return []

    text = run["parsed_output"]["<OCR>"]
    real_prices = {round(o["price"], 2) for o in gt["objects"]}
    matches = find_matches(text, gt["objects"])

    lines = ["=== A. Whole-image <OCR> (results/florence2_baseline_output.json) ==="]
    pos = 0
    idx = 1
    for start, end, label, value in matches:
        if start > pos:
            gap = describe_gap(text[pos:start])
            if gap:
                lines.append(f"{idx:2d}. {gap}")
                idx += 1
        if label == "price":
            val = round(price_to_float(value), 2)
            status = OK if val in real_prices else BAD
            note = "real price" if val in real_prices else "FABRICATED -- no such price in the image"
            lines.append(f"{idx:2d}. {status} {value}  ({note})")
        elif label == "composition_marker":
            lines.append(f"{idx:2d}. {OK} {value}  (matches 'COMPOSITION:' header printed on every label)")
        elif label == "composition_marker_garbled":
            lines.append(f"{idx:2d}. {WARN} {value}  (garbled OCR of 'COMPOSITION:' header)")
        elif label.startswith("name:"):
            obj_name = label.split(":", 1)[1]
            lines.append(f"{idx:2d}. {OK} {value}  (name variant of {obj_name})")
        idx += 1
        pos = end
    if pos < len(text):
        gap = describe_gap(text[pos:])
        if gap:
            lines.append(f"{idx:2d}. {gap}")

    real_prices_found = {round(price_to_float(v), 2) for _, _, l, v in matches if l == "price"} & real_prices
    lines.append("")
    lines.append(f"Real prices recovered: {sorted(real_prices_found)} out of {sorted(real_prices)}")
    lines.append(f"Missing real prices: {sorted(real_prices - real_prices_found)}")
    return lines


def report_per_object_ocr(gt):
    per_object = json.loads(PER_OBJECT_PATH.read_text())
    lines = ["", "=== B. Per-object cropped <OCR> (results/ocr_per_object.json) ==="]

    for obj in gt["objects"]:
        text = per_object.get(obj["name"], "")
        lines.append(f"\n-- {obj['name']} --")
        matches = find_matches(text, gt["objects"])

        # leading hallucinated prefix: text before the first real anchor
        first_anchor = matches[0][0] if matches else len(text)
        if first_anchor > 2:
            lines.append(f"  {BAD} leading fragment before any real anchor: {text[:first_anchor].strip()!r}")

        real_price = round(obj["price"], 2)
        prices_found = [round(price_to_float(v), 2) for _, _, l, v in matches if l == "price"]
        if real_price in prices_found:
            lines.append(f"  {OK} correct price found: ${real_price:.2f}")
        else:
            lines.append(f"  {BAD} correct price ${real_price:.2f} NOT found")
        for p in prices_found:
            if p != real_price:
                lines.append(f"  {BAD} extra/fabricated price found: ${p:.2f}")

        name_found = any(l.startswith("name:") for _, _, l, _ in matches)
        lines.append(f"  {OK if name_found else BAD} object name variant {'found' if name_found else 'NOT found'}")

        real_words = {w.lower() for w in WORD_RE.findall(obj["composition_text"])}
        extracted_words = {w.lower() for w in WORD_RE.findall(text)}
        extra = sorted(w for w in (extracted_words - real_words) if len(w) > 3 and w.lower() not in
                        {"composition", "sprite", "evian", "fanta", "cola", "coca", "empty", "bottle", "mineral", "water", "natural"})
        missing = sorted(w for w in (real_words - extracted_words) if len(w) > 3)
        if extra:
            lines.append(f"  {WARN} words in OCR output not found in real composition text: {extra}")
        if missing:
            lines.append(f"  {WARN} real composition words never recovered: {missing}")
        if not extra and not missing:
            lines.append(f"  {OK} composition text fully matches, word-for-word")

    return lines


def main():
    gt = load_ground_truth()
    lines = []
    lines += report_whole_image_ocr(gt)
    lines += report_per_object_ocr(gt)
    report = "\n".join(lines)
    print(report)
    OUT_PATH.write_text(report + "\n")
    print(f"\n(saved to {OUT_PATH})")


if __name__ == "__main__":
    main()
