"""
Check the Stata provenance markers of the package (plan point A.5.5).

Every function ported from Stata carries a reference to the line(s) of the
pinned ``xtabond2`` source it reproduces, written ``xtabond2.mata:417``,
``xtabond2.mata:412-414`` or ``xtabond2.mata:474-476,525`` (``xtabond2.ado:N``
for the ado file), usually as ``# Stata: xtabond2.mata:...`` (ARCHITECTURE.md,
rule 8). This tool:

* lists every reference with the cited source line, so it can be eyeballed;
* fails if a reference points outside the file, or if the local source is not
  the pinned version (line numbers are only meaningful for that version);
* lists the functions of ported modules that carry no line reference yet
  (``--missing``); a function with no Stata counterpart says so with
  ``# Stata: none (reason)``.

Stata's sources are not redistributed with the package. They are read from
``$XTABOND2_SRC`` or ``~/ado/plus/x``; without them the tool says so and
exits 0 (the continuous integration has no Stata).

Usage::

    python tools/provenance.py             # references + cited lines
    python tools/provenance.py --missing   # also the functions without any
    python tools/provenance.py --check     # quiet; exit 1 on a bad reference
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "src" / "pyxtabond2"

# Pinned upstream version: every line number in the package refers to it.
PINNED = {
    "xtabond2.mata": "739ab130faf90c0a7147f6fcadc72777",
    "xtabond2.ado": "93ef0150773a17f2e786a5b775315d10",
}
PINNED_VERSION = "xtabond2 3.7.2, 9 February 2025"

# Modules whose functions port Stata code (stateless helpers, kernels and the
# 0.0.4 facades until block E moves their logic down). Others (io, reporting,
# compatibility modules) have no Stata counterpart.
PORTED = (
    "core/",
    "kernels/",
    "data/transforms.py",
    "instruments/",
    "estimation/",
    "selection/",
    "public/builder.py",
    "public/diff_sargan.py",
    "public/engine.py",
    "public/estimator.py",
    "public/panel.py",
)

REF = re.compile(r"xtabond2\.(mata|ado):(\d+(?:-\d+)?(?:,\s*\d+(?:-\d+)?)*)")
NONE = re.compile(r"Stata: none\b")


def source_dir() -> Path:
    return Path(os.environ.get("XTABOND2_SRC", Path.home() / "ado" / "plus" / "x"))


def load_sources(directory: Path) -> dict[str, list[str]] | None:
    sources = {}
    for name, md5 in PINNED.items():
        path = directory / name
        if not path.exists():
            return None
        data = path.read_bytes()
        if hashlib.md5(data).hexdigest() != md5:  # noqa: S324 (identity, not security)
            sys.exit(
                f"{path} is not the pinned {PINNED_VERSION}: line references would "
                "be meaningless. Install that version or update PINNED and every reference."
            )
        sources[name] = data.decode("latin-1").splitlines()
    return sources


def parse_ranges(spec: str) -> list[tuple[int, int]]:
    out = []
    for part in spec.split(","):
        a, _, b = part.strip().partition("-")
        out.append((int(a), int(b or a)))
    return out


def find_refs() -> list[tuple[Path, int, str, list[tuple[int, int]]]]:
    refs = []
    for path in sorted(PKG.rglob("*.py")):
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            refs.extend(
                (path, lineno, f"xtabond2.{m.group(1)}", parse_ranges(m.group(2)))
                for m in REF.finditer(line)
            )
    return refs


def functions_without_refs() -> list[str]:
    missing = []
    for path in sorted(PKG.rglob("*.py")):
        rel = path.relative_to(PKG).as_posix()
        if not rel.startswith(PORTED) or path.name == "__init__.py":
            continue
        lines = path.read_text(encoding="utf-8").splitlines()
        tree = ast.parse("\n".join(lines))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                body = "\n".join(lines[node.lineno - 1 : node.end_lineno])
                if not (REF.search(body) or NONE.search(body)):
                    missing.append(f"{rel}:{node.lineno} {node.name}")
    return missing


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="quiet; exit 1 on a bad reference")
    parser.add_argument("--missing", action="store_true", help="list functions without reference")
    args = parser.parse_args(argv)

    sources = load_sources(source_dir())
    if sources is None:
        print(f"xtabond2 sources not found in {source_dir()} (set XTABOND2_SRC); skipped.")
        return 0

    bad = 0
    refs = find_refs()
    for path, lineno, name, ranges in refs:
        where = f"{path.relative_to(ROOT).as_posix()}:{lineno}"
        n_lines = len(sources[name])
        for a, b in ranges:
            if not (1 <= a <= b <= n_lines):
                bad += 1
                print(f"BAD  {where}: {name}:{a}-{b} outside 1..{n_lines}")
            elif not args.check:
                cited = sources[name][a - 1].strip()[:90]
                span = f"{a}" if a == b else f"{a}-{b}"
                print(f"{where:<45} {name}:{span:<9} | {cited}")
    if args.missing:
        missing = functions_without_refs()
        print(f"\nFunctions of ported modules without a line reference ({len(missing)}):")
        for item in missing:
            print("  ", item)
    print(f"\n{len(refs)} reference(s), {bad} bad; pinned source: {PINNED_VERSION}.")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
