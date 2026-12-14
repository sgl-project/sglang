"""Scores of an OCR output against the known text and boxes of a synthetic page."""

import json
import re

try:
    from rapidfuzz.distance import Levenshtein

    def _distance(a, b):
        return Levenshtein.distance(a, b)

except ImportError:  # slow, only for small local dry runs

    def _distance(a, b):
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            cur = [i]
            for j, cb in enumerate(b, 1):
                cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (ca != cb)))
            prev = cur
        return prev[-1]


_KEEP = re.compile(r"[^0-9a-z一-鿿]")
_TAG = re.compile(r"<[^>]{0,40}>")


def normalize(text):
    """Lower-case letters, digits and CJK only: layout marks and markup do not count."""
    return _KEEP.sub("", _TAG.sub(" ", text or "").lower())


def cer(output, reference):
    """Edit distance over the reference length, on normalized text."""
    out, ref = normalize(output), normalize(reference)
    if not ref:
        return None
    return round(_distance(out, ref) / len(ref), 4)


def text_distance(a, b):
    """Normalized edit distance between two outputs, on raw text."""
    a, b = a or "", b or ""
    if not a and not b:
        return 0.0
    return round(_distance(a, b) / max(len(a), len(b)), 4)


def line_recall(output, lines):
    """Share of reference lines whose normalized text appears in the output."""
    out = normalize(output)
    wanted = [normalize(line) for line in lines if normalize(line)]
    if not wanted:
        return None
    return round(sum(line in out for line in wanted) / len(wanted), 4)


def parse_spotting(output):
    """[(text, [xmin, ymin, xmax, ymax])] from the JSON spotting answer; tolerant."""
    text = output or ""
    start, end = text.find("["), text.rfind("]")
    items = None
    if start != -1 and end > start:
        try:
            items = json.loads(text[start : end + 1])
        except ValueError:
            items = None
    found = []
    if isinstance(items, list):
        for item in items:
            if not isinstance(item, dict):
                continue
            box = item.get("box")
            if isinstance(box, list) and len(box) == 4:
                try:
                    found.append((str(item.get("text", "")), [float(v) for v in box]))
                except (TypeError, ValueError):
                    pass
        return found
    pattern = re.compile(
        r'"box"\s*:\s*\[\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\]'
        r'\s*,\s*"text"\s*:\s*"([^"]*)"'
    )
    for match in pattern.finditer(text):
        found.append((match.group(5), [float(match.group(i)) for i in range(1, 5)]))
    return found


def iou(a, b):
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, right - left) * max(0.0, bottom - top)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def spotting_score(output, gt_lines):
    """Mean IoU over reference lines: each line takes the best box with the same text."""
    predicted = parse_spotting(output)
    if not gt_lines:
        return None
    by_text = {}
    for text, box in predicted:
        by_text.setdefault(normalize(text), []).append(box)
    ious, matched = [], 0
    for line in gt_lines:
        boxes = by_text.get(normalize(line["text"]), [])
        if boxes:
            matched += 1
            ious.append(max(iou(box, line["box"]) for box in boxes))
        else:
            ious.append(0.0)
    return {
        "boxes": len(predicted),
        "text_matched": matched,
        "lines": len(gt_lines),
        "mean_iou": round(sum(ious) / len(ious), 4),
    }


def score_case(case, output):
    lines = [line["text"] for page in case["gt_lines"] for line in page]
    if not lines and case["gt_text"]:
        lines = case["gt_text"].split("\n")
    scores = {
        "cer": cer(output, case["gt_text"]),
        "line_recall": line_recall(output, lines),
    }
    if case["name"].endswith("_spot"):
        scores["spot"] = spotting_score(output, case["gt_lines"][0])
    return scores
