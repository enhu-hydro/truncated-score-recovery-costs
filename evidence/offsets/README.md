# Computing and checking recoverability

## Input

The CSV file records.csv is a human-readable projection of ten archived hard-route score arrays at update 16. It includes only the condition, node ID, first maximum of the probe vector and C candidate scores. A float32 score is exactly representable in Python float. Each string round-trips to that float. check.py verifies the entire projection and the file hashes, including every row against its archived NPZ file. It opens only the numeric arrays needed for this check.

To apply the complete-table search of Supplementary Section VII to another finite table, use the following header with two or more consecutive score columns.

```
condition,node_id,probe_class,s0,s1,s2
```

Use one row per decision. Provide an integer node_id unique within a condition and a zero-based reference class. The ID and the class occupy separate columns. Within one condition all rows have the same positive number of scores, at least two. Only trailing empty score columns are allowed when conditions have different widths. Decimal scores are parsed as binary64, then treated as exact dyadic numbers. Use round-tripping strings to preserve the intended binary scores. All ties select the smallest class index. No ground truth is used.

```
python -I -B offsets/derive.py --table offsets/records.csv --max-errors 2 --offsets --outputs
```

The first returned offset is a feasible witness. Alternative parameters can induce the same predictions. Each dictionary printed with --outputs replaces the probe decision on just those rows, giving one complete optimal output vector per condition. Take the Cartesian product only for conditions with independent offsets. Search and enumeration can be exponential. Raising the budget increases time and memory. The recursive implementation targets small omission counts.

## Requiring a single reference decision

Run the following command to compare the unrestricted and constrained counts for one group. It uses only the score table and probe classes.

```
python -I -B offsets/derive.py --require Q-Amazon-s5 431 --max-errors 2 --offsets
```

The first search permits at most two misses across the condition. The second removes the 114 necessary pairwise conflicts and permits at most two further misses. The results are 510 and 398 matches, a cost of 112. The second cap applies to the residual problem, so a large number of direct conflicts does not cause a deep search. Any remaining conflicting cycles still require branching. If a cap is exhausted, the command reports an upper bound and leaves the exact cost unknown. For a different log supply --table with its CSV path and pass its own condition and row ID. Use --outputs in a separate call for the unrestricted output vectors.

## Code map

- derive.py implements the complete-table search of Supplementary Section VII. A sorted list per ordered class pair stores the integer costs. The first entry outside the current omission set suffices. At depth k this reads at most k+1 entries per list. The distances used for forced decisions are recomputed with unscaled margins. When an omitted row has no forced answer the enumeration tries joint assignments, subject to a final feasibility check. This avoids combining incompatible predictions.
- certificate.json contains one short witness per condition, original file hashes, expected counts and the two disjoint conflict pairs. The unconstrained witness numerators are in thousandths. The separate witness requiring node 431 uses the explicit denominator in the required_row field. check.py verifies the short certificate without solving an optimization problem.
- all_optima.py calls the solver before reading the certificate. It then implements a second direct calculation for the five-class proof and its two witnesses. The archive-specific checks use the known comparison rows. The prediction count concerns distinct output vectors only.
- verified/individual.csv lists the maximum when each reference decision is required in isolation. The cost is zero for every row absent from at least one optimal error set. The remaining singleton has a tight certificate from its two-row conflicts. For general instances use solve(rows, budget, required=[row_id]) on exact Fraction inputs. The integer scaling accommodates rational scores from both completions. A successful minimum in the protected problem must also account for longer cycles. The archive-specific check stops if removing all pairwise conflicts with the required row fails to yield feasibility.
- verified/bounds.csv gives both targets for all ten conditions. verified/disputed.csv contains every row that disagrees with the probe under any maximizer or the validation nearest neighbor. verified/thresholds.csv, verified/witnesses.csv and verified/forced.csv give the bounds, short witnesses and path margins. Exact fractions in these files take precedence over rounded display values.
- selftest.py uses fixed small constraint systems to check search logic, handling of equalities, the reachable-set boundary, multiple choices on omitted rows and corruption of a certificate. These are software regression checks.

The archive-specific all_optima.py expects the supplied scores and frozen historical comparisons. Use offsets/derive.py for complete tables, log/derive.py for the ordinary log certificate, and identification/audit.py for records with extra prefix lists.

