"""sciencemut command line."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from . import oracles, operators, runner


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="sciencemut", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("mutate", help="inject science-mistake mutants and run the tests")
    m.add_argument("root", type=Path, help="project root (where pytest runs)")
    m.add_argument("--src", required=True, help="package directory or file, relative to root")
    m.add_argument("--max", type=int, default=200, help="max mutants (random sample)")
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--python", default=sys.executable, help="interpreter with the project's dependencies")
    m.add_argument("--ops", default="", help="comma-separated operator names (default: all)")
    m.add_argument("pytest_args", nargs="*", help="extra arguments for pytest, e.g. a tests path")

    o = sub.add_parser("oracles", help="classify where each test's expected values come from")
    o.add_argument("tests", type=Path)
    o.add_argument("--src", type=Path, required=True, help="code under test")
    o.add_argument("--per-test", action="store_true")

    sub.add_parser("operators", help="list mutation operators")

    a = ap.parse_args(argv)
    if a.cmd == "operators":
        for op in operators.ALL:
            print(f"{op.name:12s} {op.description}")
        return 0
    if a.cmd == "mutate":
        ops = [operators.BY_NAME[n] for n in a.ops.split(",") if n] or None
        res = runner.run(a.root, a.src, a.pytest_args, max_mutants=a.max, seed=a.seed, python=a.python,
                         ops=ops, log=lambda s: print(s, file=sys.stderr))
        print(json.dumps(res, indent=2))
        return 0 if "error" not in res else 2
    if a.cmd == "oracles":
        rows = oracles.scan(a.tests, a.src)
        c = Counter(r.klass for r in rows)
        out = {"tests": len(rows),
               "classes": {k: {"count": c.get(k, 0), "meaning": oracles.MEANING[k]} for k in oracles.CLASSES}}
        if a.per_test:
            out["per_test"] = [r.__dict__ for r in rows]
        print(json.dumps(out, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
