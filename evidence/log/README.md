# Exact attainable costs

## Constructions

Run `python -I -S -B log/distinct.py` from the archive root to check the eight-row log, the example with a missing reference and a short list of cases in Theorem 4. The last cases include four classes with attainable costs 1, 3 and 5, keeping the full optimal region fixed. The checks project subsets to one query coordinate. They compare all critical equalities and open intervals, with the omitted rivals at their caps and then with their constraints removed. They also bound every omitted rival over the entire optimal region in the new family. The proof of the characterization for arbitrary input sets is in Section I of the supplement. These examples are mathematical constructions.

## General solver

Use rational numbers as JSON integers or strings such as `"-3/4"`. Give class IDs 0 through C−1, unique integer row IDs and the reference class on each row. Lower class IDs win ties. An ordinary top list can use either of two input forms.

```json
{"classes":3,"top":[[0,1,[[2,3],[1,0]]],[1,2,[[2,0],[1,-1]]]]}
```

The outer object is optional when the class count is passed explicitly. Put named scores in decreasing order using class priority on ties. Each unreported score must leave the list unchanged. Known reference scores need not be the largest. Empty score lists are allowed for the general row model.

```text
python -I -S -B log/arrangement.py log/construction.json 0
```

For a bare list use the same command with `--classes C`. For general row constraints use an object with fields `classes` and `rows`. Each row contains an ID, reference and list of bounds. The bound `[a,b,"<=",c]` means p[a] − p[b] ≤ c. The third field may also be `"<"`. Each class coordinate stores its reference margin, with the reference coordinate equal to zero. Coordinate C stores the reference score itself. Fix a visible value y at class j by `[C,j,"<=",y]` and `[j,C,"<=",-y]` with numerical IDs and numerical constants substituted. Each unobserved class h below the cutoff f has bound `[C,h,"<=",f]`. Use a strict inequality if h would win a tie with the final recorded class. Inequalities are local to their row.

The result is an explicit list of attainable costs, never an endpoint pair. Thus `[1,3]` excludes 2. The solver uses lazy sign splitting, strict Fourier–Motzkin elimination, and the two orientations of the difference of maxima. See Supplementary Section II for the proof. The tests include a score change of exactly 10 to the power −32 next to a threshold. Use this program on small examples. It has no user-defined cutoff and can require substantial memory and time. No scalability claim is made.

## Discovering short certificates

`log/derive.py` expects the bare list form and one missing score per row. It infers C as the row width plus one. It requires a single hidden reference class and the threshold and cover tests in Section V of the paper. It either certifies inclusive integer ranges, or reports that the derivation is inconclusive. Do not infer impossibility from failure of this sufficient procedure. Optional reply files are lists of pairs `[row ID, exact missing score]`. Repeated IDs or scores inconsistent with the top list are rejected. The output describes a single fixed query.

```text
python -I -S -B log/derive.py log/ordinary.json 431
python -I -S -B log/derive.py log/ordinary.json 431 log/examples/constructed_38_missing_N.json
python -I -S -B log/derive.py log/ordinary.json 431 log/examples/constructed_38_missing_U.json
python -I -S -B log/derive.py log/ordinary.json 431 log/examples/constructed_39.json
```

## Independent checks on the supplied case

```text
python -I -S -B log/matching.py --table
python -I -S -B log/check_integer.py
python -I -S -B log/verify.py plain
python -I -S -B log/verify.py reference
python -I -S -B log/verify.py actual
```

These check fixed proposed paths, numerical witnesses and the observed answers independently of their discovery. The commands open only the specified level of log data. The programs with explicit imports from neighboring modules (such as `examples.py`) are already included in `log/run_checks.py`, which makes the directory available in the isolated interpreter. The final provenance command reads the full score CSV only after the other checks. All sample data and constructed witnesses are also listed in the root manifest.


## Before and after access

The following commands use `access.py` and its neighbor `derive.py`. The first sees only the ordinary log. By Theorem 7 it returns bounds on deterministic worst-case depth for every integer budget at which the answer can vary. These bounds coincide for row 431. The last budget is the largest one for which the decision can vary. If the bounds differ on another input, the last budget has the reported exact depth, and no assertion of exactness is made for the other budgets.

```text
python -I -S -B log/access.py log/ordinary.json 431
python -I -S -B log/access.py log/ordinary.json 431 log/nine.json log/thirty.json --budget 100
```

The second command also receives all realized values on N and U. It finds minimum certificates for the realized cost and the specified budget. One reply reveals an entire left neighborhood or settles one threshold comparison. The computation uses path prefixes and minimum-cost matchings, as proved in Supplementary Section IV. A certificate selected this way assumes the answers are known. `check_access.py` checks the formulas against direct decision trees and enumeration on finite adjacency truth tables. Invoke it through `run_checks.py`.
