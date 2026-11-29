"""Run the test suite once per mutant and record which mistakes it notices."""
from __future__ import annotations

import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from . import operators


@dataclass
class Result:
    file: str
    operator: str
    lineno: int
    before: str
    after: str
    outcome: str  # killed | survived | timeout


def _pytest(workdir: Path, test_args: list[str], timeout: float, python: str) -> tuple[str, float]:
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    t0 = time.time()
    try:
        p = subprocess.run([python, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", "--no-header",
                            "-o", "addopts=", *test_args], cwd=workdir, env=env, capture_output=True,
                           timeout=timeout)
    except subprocess.TimeoutExpired:
        return "timeout", time.time() - t0
    return ("pass" if p.returncode == 0 else "fail"), time.time() - t0


def source_files(root: Path, src: str) -> list[Path]:
    base = root / src
    files = [base] if base.is_file() else sorted(base.rglob("*.py"))
    return [f for f in files if not f.name.startswith("test") and "tests" not in f.relative_to(root).parts
            and f.name != "conftest.py" and "_version" not in f.name]


def run(root: Path, src: str, test_args: list[str], max_mutants: int = 200, seed: int = 0,
        timeout_factor: float = 5.0, python: str = sys.executable, ops=None, log=print) -> dict:
    ops = ops or operators.ALL
    tmp = Path(tempfile.mkdtemp(prefix="sciencemut-"))
    work = tmp / "w"
    shutil.copytree(root, work, ignore=shutil.ignore_patterns(".git", "__pycache__", "*.egg-info", ".tox"))
    status, base_t = _pytest(work, test_args, timeout=600, python=python)
    if status != "pass":
        shutil.rmtree(tmp, ignore_errors=True)
        return {"error": f"baseline test run did not pass ({status})"}
    timeout = max(10.0, base_t * timeout_factor)

    candidates = []
    for f in source_files(work, src):
        try:
            text = f.read_text(encoding="utf-8")
            sites = operators.find_sites(text, ops)
        except (SyntaxError, UnicodeDecodeError):
            continue
        candidates += [(f, text, s) for s in sites]
    rng = random.Random(seed)
    total_sites = len(candidates)
    if len(candidates) > max_mutants:
        candidates = rng.sample(candidates, max_mutants)

    results = []
    for i, (f, text, site) in enumerate(candidates, 1):
        try:
            mutated = operators.apply(text, site)
        except Exception:
            continue
        f.write_text(mutated, encoding="utf-8")
        status, _ = _pytest(work, test_args, timeout=timeout, python=python)
        f.write_text(text, encoding="utf-8")
        outcome = {"pass": "survived", "fail": "killed", "timeout": "timeout"}[status]
        results.append(Result(str(f.relative_to(work)), site.operator, site.lineno, site.before, site.after, outcome))
        if log and i % 20 == 0:
            log(f"  {i}/{len(candidates)} mutants")
    shutil.rmtree(tmp, ignore_errors=True)
    return summarize(results, total_sites, base_t)


def summarize(results: list[Result], total_sites: int, base_t: float) -> dict:
    by_op = defaultdict(Counter)
    for r in results:
        by_op[r.operator][r.outcome] += 1
    table = {}
    for op, c in sorted(by_op.items()):
        n = sum(c.values())
        table[op] = {"mutants": n, "killed": c["killed"] + c["timeout"], "survived": c["survived"],
                     "kill_rate": round((c["killed"] + c["timeout"]) / n, 3) if n else None}
    n = len(results)
    killed = sum(1 for r in results if r.outcome != "survived")
    return {
        "sites_found": total_sites,
        "mutants_run": n,
        "kill_rate": round(killed / n, 3) if n else None,
        "baseline_seconds": round(base_t, 2),
        "by_operator": table,
        "survivors": [asdict(r) for r in results if r.outcome == "survived"],
    }
