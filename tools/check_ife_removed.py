"""Check that the IFE-GMM has left the repository (plan point B.3.5).

Searches the tracked files with ``git grep`` for the words of the removed estimator and fails on
any hit that is not a known false positive. The allowed hits are the ordinary uses of "factor"
(the small-sample cluster correction ``N_c/(N_c-1)``, ``pd.factorize``), words that merely contain
"ife" ("proliferation", "refactors") and the two API-freeze files, which name the removed options
in order to check that they stay removed.

Usage::

    python tools/check_ife_removed.py     # exit 1 and list the hits when a trace remains
"""

from __future__ import annotations

import re
import subprocess
import sys

PATTERN = r"ife|interactive fixed|factor|pca|jackknife|numfac"

#: Files that name the removed API on purpose (they test that it is gone).
ALLOWED_FILES = {
    "tests/api/api_baseline.py",
    "tests/api/test_public_api.py",
    "tools/check_ife_removed.py",
}

#: Whole words that contain the pattern without being about the IFE-GMM.
ALLOWED_WORDS = {
    "factor",
    "factors",
    "_factor",
    "_cluster_qc_factor",
    "cluster_qc_factor",
    "factorize",
    "factorisation",  # Cholesky (core/linalg.py)
    "cho_factor",
    "proliferation",
    "proliferate",
    "refactor",
    "refactors",
    "check_ife_removed",  # this tool's own name, run by the CI
}

_WORD = re.compile(r"\w*(?:" + PATTERN + r")\w*", re.IGNORECASE)


def hits() -> list[str]:
    """Lines of tracked text files that still mention the IFE-GMM."""
    out = subprocess.run(
        ["git", "grep", "-I", "-n", "-i", "-E", PATTERN],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if out.returncode not in (0, 1):
        raise RuntimeError(out.stderr.strip())
    bad = []
    for line in out.stdout.splitlines():
        path, _, text = line.partition(":")
        if path in ALLOWED_FILES:
            continue
        words = {w.lower() for w in _WORD.findall(text.partition(":")[2])}
        if words - ALLOWED_WORDS:
            bad.append(line)
    return bad


def main() -> int:
    bad = hits()
    for line in bad:
        print(line)
    print(f"{len(bad)} IFE-GMM trace(s) outside the known false positives.")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
