#!/usr/bin/env python3
"""Convert source.py (with `# CELL:md` and `# CELL:code` markers) to a clean .ipynb."""
import json
import re
from pathlib import Path

SRC = Path(__file__).parent / "source.py"
OUT = Path(__file__).parent.parent / "final_benchmark.ipynb"

text = SRC.read_text()
# Split on cell markers
parts = re.split(r"^# CELL:(md|code)\s*$", text, flags=re.MULTILINE)
# parts[0] is anything before first marker; parts[1::2] are kinds; parts[2::2] are bodies.
cells = []
if parts[0].strip():
    # Unlabeled preamble — treat as code
    pass
for kind, body in zip(parts[1::2], parts[2::2]):
    body = body.strip("\n")
    # Strip leading "# " from markdown lines
    if kind == "md":
        lines = body.split("\n")
        stripped = []
        for ln in lines:
            if ln.startswith("# "):
                stripped.append(ln[2:])
            elif ln.startswith("#"):
                stripped.append(ln[1:])
            else:
                stripped.append(ln)
        src = "\n".join(stripped).strip() + "\n"
        cells.append({
            "cell_type": "markdown",
            "metadata": {},
            "source": src.splitlines(keepends=True),
        })
    else:
        src = body.strip("\n") + "\n"
        cells.append({
            "cell_type": "code",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": src.splitlines(keepends=True),
        })

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12.0"},
        "kaggle": {
            "accelerator": "none",
            "dataSources": [],
            "isInternetEnabled": True,
            "language": "python",
            "sourceType": "notebook",
            "isGpuEnabled": False,
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUT.write_text(json.dumps(nb, indent=1))
print(f"Wrote {OUT} ({OUT.stat().st_size} bytes, {len(cells)} cells)")
