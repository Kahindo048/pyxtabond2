"""Freeze the Stata results into ``tests/golden/golden_master.json`` (plan point D.2.4).

The frozen file lets the test suite run without Stata. Run it after (re)generating the Stata
outputs with ``validation/run_stata.ps1 -Do validation/stata/cases.do`` (PowerShell only).

Usage::

    python -m validation.freeze
"""

from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path
from typing import Any

from validation.cases import CASES, OUT_DIR, STATA_DIR
from validation.compare import load_stata

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests" / "golden" / "golden_master.json"


def xtabond2_version(log: Path = STATA_DIR / "_run_cases.log") -> str:
    """The ``*! xtabond2 ...`` line printed by ``which xtabond2`` in the cases log (D.1.2)."""
    m = re.search(r"\*! (xtabond2 [^\r\n]+)", log.read_text(encoding="utf-8", errors="replace"))
    if not m:
        raise RuntimeError(f"no 'which xtabond2' output in {log}")
    return m.group(1).strip()


def freeze(out_dir: Path = OUT_DIR, path: Path = GOLDEN) -> dict[str, Any]:
    """Write the golden master of every case and return it."""
    master = {
        "meta": {
            "stata": "Stata 17.0 MP (batch, PowerShell)",
            "xtabond2": xtabond2_version(),
            "frozen_on": dt.date.today().isoformat(),
            "objects": "b, V, scal (validation.cases.SCALARS), ar (z, p), diffsargan (5 x groups)",
        },
        "cases": {
            c.tag: {k: v.tolist() for k, v in load_stata(out_dir, c.tag).items()} for c in CASES
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(master, indent=1), encoding="utf-8", newline="\n")
    return master


def load_golden(path: Path = GOLDEN) -> dict[str, Any]:
    """Read the frozen reference results."""
    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    m = freeze()
    print(f"Frozen {len(m['cases'])} case(s), {m['meta']['xtabond2']} -> {GOLDEN}")
