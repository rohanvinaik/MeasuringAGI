"""Reconstruct local_metacognitive_profiles.json from notebook cell outputs."""
import json
import re
from pathlib import Path

NB = Path("/Users/rohanvinaik/Downloads/final_colab_drive.ipynb")
OUT = Path(__file__).parent / "local_metacognitive_profiles_partial.json"

nb = json.loads(NB.read_text())

rx_model = re.compile(r"\[(\d+)/14\] (local/[^\s]+)")
rx_perturb = re.compile(
    r"perturb: semantic=([\d.]+) \| syntactic=([\d.]+) \| pragmatic=([\d.]+) \| length=([\d.]+) \| adversarial=([\d.]+) \| var=([\d.]+)"
)
rx_gate = re.compile(r"gate: d=([+-]?[\d.]+) c=([+-]?[\d.]+) lift=([+-]?[\d.]+)")
rx_pressure = re.compile(r"pressure: ([\d.]+)")
rx_comp = re.compile(r"composition: a=([\d.]+) b=([\d.]+) j=([\d.]+) idx=([\d.]+)")
rx_l2g = re.compile(r"l2g: ([\d.]+)\s+nsc: ([\d.]+)")
rx_ci = re.compile(r"CI: \[([\d.]+), ([\d.]+)\]\s+sigma_meta: (\d+)")

profiles = {}
current = None

for cell in nb["cells"]:
    if cell.get("cell_type") != "code":
        continue
    for out in cell.get("outputs", []):
        text = out.get("text") or out.get("data", {}).get("text/plain") or ""
        if isinstance(text, list):
            text = "".join(text)
        for line in text.splitlines():
            m = rx_model.search(line)
            if m:
                current = m.group(2)
                profiles[current] = {"source": "local"}
                continue
            if not current:
                continue
            p = profiles[current]
            if m := rx_perturb.search(line):
                p["sensitivity"] = {
                    "semantic": float(m.group(1)),
                    "syntactic": float(m.group(2)),
                    "pragmatic": float(m.group(3)),
                    "length": float(m.group(4)),
                    "adversarial": float(m.group(5)),
                }
                p["variance"] = float(m.group(6))
            elif m := rx_gate.search(line):
                p["gate_direct_acc"] = float(m.group(1))
                p["gate_committed_acc"] = float(m.group(2))
                p["gate_lift"] = float(m.group(3))
            elif m := rx_pressure.search(line):
                p["pressure_acc"] = float(m.group(1))
            elif m := rx_comp.search(line):
                p["composition"] = {
                    "a_acc": float(m.group(1)),
                    "b_acc": float(m.group(2)),
                    "j_acc": float(m.group(3)),
                    "index": float(m.group(4)),
                }
            elif m := rx_l2g.search(line):
                p["l2g_score"] = float(m.group(1))
                p["negative_sc_f1"] = float(m.group(2))
            elif m := rx_ci.search(line):
                p["eb_confidence"] = {"lower": float(m.group(1)), "upper": float(m.group(2))}
                p["sigma_meta"] = {"mean": int(m.group(3))}

# drop incomplete (model printed header but no metrics)
profiles = {k: v for k, v in profiles.items() if "sensitivity" in v}

OUT.write_text(json.dumps(profiles, indent=2))
print(f"Wrote {len(profiles)} profiles → {OUT}")
for k in profiles:
    print(f"  {k}")
