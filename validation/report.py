"""Compare every case with its Stata export and print the report (plan point D.2.6).

Usage::

    python -m validation.report            # all cases, from validation/out (Stata run)
    python -m validation.report --golden   # all cases, from tests/golden/golden_master.json
    python -m validation.report p_s2r ...  # some cases
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from validation.cases import CASES, OUT_DIR
from validation.compare import compare_case, load_stata, report
from validation.deviations import KNOWN
from validation.runner import run


def stata_side(tag: str, golden: bool) -> dict[str, np.ndarray]:
    if golden:
        from validation.freeze import load_golden

        return {k: np.array(v, dtype=float) for k, v in load_golden()["cases"][tag].items()}
    return load_stata(OUT_DIR, tag)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("tags", nargs="*")
    parser.add_argument("--golden", action="store_true")
    args = parser.parse_args(argv)
    tags = args.tags or [c.tag for c in CASES]
    n_fail = n_known = 0
    for tag in tags:
        diffs = compare_case(run(tag), stata_side(tag, args.golden))
        ok = all(d.ok for d in diffs)
        known = KNOWN.get(tag)
        if not ok and known:
            n_known += 1
            print(report(tag, diffs).replace("[FAIL]", "[KNOWN]", 1) + f"\n  -> {known}")
        elif not ok:
            n_fail += 1
            print(report(tag, diffs))
        else:
            print(f"[PASS] case {tag}")
    n_ok = len(tags) - n_fail - n_known
    print(f"\n{n_ok} pass, {n_known} known deviation(s), {n_fail} fail, out of {len(tags)}.")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
