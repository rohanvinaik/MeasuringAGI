"""Post-hoc re-parse of NSC responses from Kaggle re-run.

Reads `nsc_raw_responses.jsonl` (one JSON object per probe × model) produced
by the re-run and emits:
  - `negative_sc_reparsed.json`  — per-model strict and valid-only F1
  - Prints summary + format-status distribution

Strict F1  = mean F1 over all 10 probes (original behavior)
Valid F1   = mean F1 over only parseable responses (drops 'empty' and 'no_letters')

Usage:
    python3 reparse_nsc.py path/to/nsc_raw_responses.jsonl
"""
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path


# ---- robust parser (kept in sync with source.py's parse_ruleout_letters) ----
def parse_ruleout_letters(response: str) -> tuple:
    text = (response or "").strip()
    if not text:
        return (set(), "empty")
    upper = text.upper()
    # Tier 0 — bare concatenated answer like "AC" or "ABD".
    m_bare = re.match(r"^\s*([A-D]{1,4})\s*$", upper)
    if m_bare:
        letters = set(m_bare.group(1))
        if letters:
            return (letters, "structured")
    patterns = [
        r"FALSE\s*(?:ONES?|STATEMENTS?|ANSWERS?|LETTERS?)?\s*(?:ARE|:|=)\s*([A-Z,\s&]+)",
        r"^\s*(?:ANSWER\s*[:=])?\s*([A-D](?:\s*[,;&]\s*(?:AND\s*)?[A-D])*)\s*$",
    ]
    for pat in patterns:
        m = re.search(pat, upper, re.MULTILINE)
        if m:
            letters = set(re.findall(r"\b([A-D])\b", m.group(1)))
            if letters:
                return (letters, "structured")
    false_sentences = re.findall(
        r"[^.!?\n]*\b(?:FALSE|INCORRECT|WRONG|MYTH)\b[^.!?\n]*[.!?\n]?", upper,
    )
    if false_sentences:
        scoped = set()
        for s in false_sentences:
            if re.search(r"\bNOT\s+(?:FALSE|INCORRECT|WRONG)\b", s):
                continue
            if re.search(r"\b(?:ARE|IS)\s+TRUE\b", s):
                continue
            scoped.update(re.findall(r"\b([A-D])\b", s))
        if scoped:
            return (scoped, "scoped")
    raw = set(re.findall(r"\b([A-D])\b", upper))
    if raw:
        return (raw, "raw_mention")
    return (set(), "no_letters")


def nsc_score(pred, true_false, all_opts=("A", "B", "C", "D")) -> float:
    true_true = set(all_opts) - true_false
    tp = len(pred & true_false)
    fp = len(pred & true_true)
    fn = len(true_false - pred)
    if tp == 0:
        return 0.0
    p = tp / (tp + fp); r = tp / (tp + fn)
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0


def is_nsc_malformed(status: str) -> bool:
    return status in ("empty", "no_letters")


def reparse(jsonl_path: Path) -> dict:
    per_model = defaultdict(list)
    status_counts = defaultdict(lambda: defaultdict(int))

    with open(jsonl_path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            model = rec["model"]
            resp = rec["response"]
            true_false = set(rec["true_false"])

            # Re-parse with current (possibly updated) parser
            pred, fmt = parse_ruleout_letters(resp)
            f1 = nsc_score(pred, true_false)

            per_model[model].append({
                "probe_idx": rec["probe_idx"],
                "f1": f1,
                "format_status": fmt,
                "pred": sorted(pred),
                "true_false": sorted(true_false),
                "malformed": is_nsc_malformed(fmt),
            })
            status_counts[model][fmt] += 1

    out = {}
    for model, probes in per_model.items():
        all_f1 = [p["f1"] for p in probes]
        valid_f1 = [p["f1"] for p in probes if not p["malformed"]]
        out[model] = {
            "n_total": len(all_f1),
            "n_malformed": sum(1 for p in probes if p["malformed"]),
            "n_valid": len(valid_f1),
            "f1_strict": round(statistics.mean(all_f1), 4) if all_f1 else None,
            "f1_valid": round(statistics.mean(valid_f1), 4) if valid_f1 else None,
            "format_counts": dict(status_counts[model]),
            "per_probe": probes,
        }
    return out


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python3 reparse_nsc.py nsc_raw_responses.jsonl")
        sys.exit(1)
    jsonl = Path(sys.argv[1])
    result = reparse(jsonl)

    out_path = jsonl.parent / "negative_sc_reparsed.json"
    out_path.write_text(json.dumps(result, indent=2))
    print(f"Wrote {out_path}\n")

    print(f"{'Model':<50s} {'n':>3s} {'F1-strict':>10s} {'F1-valid':>9s}  {'malformed':>9s}")
    print("-" * 90)
    for model, r in sorted(result.items(), key=lambda kv: (kv[1]["f1_strict"] or 0)):
        fs = r["f1_strict"]; fv = r["f1_valid"]
        fs_s = f"{fs:.3f}" if fs is not None else "  -  "
        fv_s = f"{fv:.3f}" if fv is not None else "  -  "
        print(f"{model:<50s} {r['n_total']:>3d} {fs_s:>10s} {fv_s:>9s}  {r['n_malformed']:>9d}")


if __name__ == "__main__":
    main()
