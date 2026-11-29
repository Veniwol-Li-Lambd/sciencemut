# sciencemut

Would your tests notice if the code silently used degrees?

`sciencemut` checks a research code's test suite against the mistakes scientific code actually makes. It has two parts.

**`sciencemut mutate`** injects one mistake at a time into the code under test and runs the tests. A mistake that the tests do not notice is reported with its file and line.

| operator | mistake it models |
|---|---|
| `angle-units` | a degrees/radians conversion is dropped |
| `log-base` | `log` and `log10` swapped |
| `ddof` | population vs sample variance (`ddof` 0 and 1) |
| `axis` | a reduction over the wrong axis |
| `mean-median` | mean and median swapped |
| `float32` | the computation silently runs in single precision |
| `unit-factor` | a missing or doubled unit conversion (x1000) |
| `off-by-one` | a loop bound one short |
| `sign` | a sign convention dropped |
| `int-div` | true division vs floor division |

**`sciencemut oracles`** reads the tests without running them and sorts each test by where its expected value comes from:

| class | meaning |
|---|---|
| `annotated` | the expected value has a stated source (`# oracle: <source>`) |
| `analytic` | a closed form (pi, sqrt, exp...) |
| `short-literal` | a short number a person could know or derive |
| `long-literal` | 10+ significant digits: most likely pasted from the code's own output |
| `derived` | computed in the test; circular if it calls the code under test |
| `non-numeric` | compares strings, booleans or None |
| `property-only` | checks shape, type, length or finiteness, no value |
| `no-assert` | runs the code and checks nothing |

When the code and its tests come from the same author, human or model, a passing suite can say little about whether the science is right. These two reports make that visible.

## Use

```
pip install -e .
sciencemut operators
sciencemut mutate path/to/project --src mypackage tests      # runs pytest once per mutant
sciencemut oracles path/to/project/tests --src path/to/project/mypackage
```

`mutate` copies the project to a temporary directory and never edits your files. It needs the project's test suite to pass first.

## Example

`tests/fixtures/orbit` is a small projectile and statistics module whose tests look reasonable. `sciencemut mutate` shows that its tests catch the dropped `deg2rad`, the `log10` swap and the wrong axis, but not `ddof=0`, `median` for `mean` or a silent `float32`: the statistics are only checked for shape.

## Early numbers

Read-only scan (`oracles`) of 18 public scientific Python repositories that keep instructions for an AI coding agent (a `CLAUDE.md` file), 12,832 test functions, November 2026: in the median repository, 51% of tests check no computed value (property-only, non-numeric or no assertion). This is a heuristic count, with no human-written comparison group yet. See `docs/scan-2026-11.md`.

## Limits

- Operators are AST rewrites for NumPy, SciPy and `math` style code. JAX, PyTorch and compiled code are only partly covered.
- `oracles` is a static heuristic. It cannot see where a number came from; it shows which tests a reviewer should look at first.
- A mutant that changes nothing observable (an equivalent mutant) is reported as a survivor.

## License

Apache-2.0.
