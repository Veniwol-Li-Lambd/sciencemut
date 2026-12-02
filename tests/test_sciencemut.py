from pathlib import Path

from sciencemut import oracles, operators, runner
from sciencemut.cli import main

FIX = Path(__file__).parent / "fixtures" / "orbit"


def ops_found(src):
    return {s.operator for s in operators.find_sites(src)}


def test_angle_site_and_apply():
    src = "import numpy as np\ndef f(a):\n    return np.sin(np.deg2rad(a))\n"
    sites = [s for s in operators.find_sites(src) if s.operator == "angle-units"]
    assert len(sites) == 1
    out = operators.apply(src, sites[0])
    assert "deg2rad" not in out and "np.sin(a)" in out


def test_ddof_added_when_missing():
    src = "import numpy as np\nx = np.std(a)\n"
    site = [s for s in operators.find_sites(src) if s.operator == "ddof"][0]
    assert "ddof=1" in operators.apply(src, site)


def test_ddof_toggled():
    src = "import numpy as np\nx = np.std(a, ddof=1)\n"
    site = [s for s in operators.find_sites(src) if s.operator == "ddof"][0]
    assert "ddof=0" in operators.apply(src, site)


def test_log_axis_float32_range():
    src = ("import numpy as np\n"
           "y = np.log(x)\nz = np.sum(a, axis=0)\nb = np.zeros(3, dtype=np.float64)\n"
           "for i in range(n):\n    pass\n")
    found = ops_found(src)
    assert {"log-base", "axis", "float32", "off-by-one"} <= found


def test_one_site_at_a_time():
    src = "import numpy as np\ny = np.log(a) + np.log(b)\n"
    sites = [s for s in operators.find_sites(src) if s.operator == "log-base"]
    assert len(sites) == 2
    outs = {operators.apply(src, s) for s in sites}
    assert len(outs) == 2
    for o in outs:
        assert o.count("log10") == 1


def test_no_annotation_mutation():
    src = "def f(x: float = 3.5) -> float:\n    return x * 2.5\n"
    sites = [s for s in operators.find_sites(src) if s.operator == "unit-factor"]
    assert {s.before for s in sites} == {"3.5", "2.5"}


def test_oracle_classes():
    rows = {r.test: r.klass for r in oracles.scan(FIX / "tests", FIX / "orbit")}
    assert rows["test_range_45"] == "annotated"
    assert rows["test_range_copied"] == "long-literal"
    assert rows["test_summary_shape"] == "property-only"
    assert rows["test_db"] == "short-literal"
    assert rows["test_smoke"] == "no-assert"


def test_derived_circular():
    import tempfile
    d = Path(tempfile.mkdtemp())
    (d / "test_x.py").write_text("from pkg import f\ndef test_a():\n    expected = f(2)\n    assert f(2) == expected\n")
    (d / "pkg.py").write_text("def f(x):\n    return x\n")
    r = oracles.scan(d / "test_x.py", d)
    assert r[0].klass == "derived" and r[0].circular_calls == ["f"]


def test_mutate_fixture_finds_survivors():
    res = runner.run(FIX, "orbit", ["tests"], max_mutants=100, log=None)
    assert "error" not in res, res
    assert res["mutants_run"] >= 5
    # The std/axis code is only checked for shape, so ddof mutants must survive.
    assert res["by_operator"]["ddof"]["survived"] >= 1
    # deg2rad is checked by value: dropping it must be caught.
    assert res["by_operator"]["angle-units"]["kill_rate"] == 1.0


def test_cli_operators(capsys):
    assert main(["operators"]) == 0
    assert "angle-units" in capsys.readouterr().out


def test_oracles_recognises_torch_asserts(tmp_path):
    from sciencemut.oracles import _expected_side
    import ast
    for src in ("torch.testing.assert_close(out, ref)", "assert torch.equal(out, ref)"):
        stmt = ast.parse(src).body[0]
        actual, expected = _expected_side(stmt)
        assert actual is not None and expected is not None, src
