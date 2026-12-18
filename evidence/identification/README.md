# Additional margin lists (Supplementary Section V)

These logs contain selection information beyond the ordinary log. For top-four scores alone, use log/ordinary.json and log/derive.py from the replication root.

Begin at the top level of the replication archive. Only Python's standard library is needed for the first four commands. The files under observed/ are independent inputs to the first two commands.

```
python -I -B identification/audit.py price identification/observed/rows.json 431
python -I -B identification/audit.py price identification/observed/top4.json 431
python -I -B identification/audit.py threshold identification/observed/rows.json 431 0
python -I -B identification/selftest.py
```

The two ranges are 7 through 117 and 89 through 117, including every integer. The threshold command asks whether a cost of at most zero is achievable. The answer here is no. For 19131 and 21775 the individual costs are zero. The scripts do not combine multiple requirements into one. These commands work without any of the model files, the full score table, witness vectors or test task labels. One can isolate the two price calls by copying only identification/audit.py, identification/endpoints.py, the selected log and offsets/derive.py, preserving the directory structure.

## Building a log

```
python -I -B identification/audit.py pack Q-Amazon-s5 mylog.json --table offsets/records.csv --budget 2 --top 4
python -I -B identification/audit.py price mylog.json 431 --residual 2
```

Use a new output name. The optional --table accepts the header described in offsets/README.md. Select one condition and choose a nonnegative integer error cap q. Store up to q+1 rows per ordered class pair, choosing smallest reference margins and then smallest row IDs. The log is intended for the case that the unrestricted minimum is at most q. The price query verifies this on the retained rows. If it fails, recover more data and increase the cap. The code builds a summary in memory from a full file. The article's row bound concerns the number of retained rows and does not bound this script's working memory.

- classes, budget and ranks record C, q and K. In endpoints.py, Log.k stores q even when q exceeds the minimum.
- ref lists all row IDs and their known reference labels. Rows and labels use integer IDs. Prefix membership ties use the lower row ID. Class ties use the lower class ID.
- prefix contains triples [reference, rival, ordered row IDs]. kept contains [row ID, full score vector] for each distinct retained row.
- visible lists the other rows with the highest K named scores in order. A zero-length visible list gives only the row ID. Scores use rational strings to avoid rounding.
- No normalization constraint or cross-row model restriction is assumed. For example, if five probabilities are known to sum to one, observing four would identify the fifth.

## Query semantics

The threshold command uses the prefix when the cap covers the optimum error count plus the allowance. A stored optimum that already matches the row also supplies a positive answer directly. An insufficient cap is reported explicitly. Use price to check both endpoints instead. For an interval [lo,hi] and allowance t, the requirement fits every completion if hi <= t, none if lo > t, and some but not all otherwise.

The price command constructs two completions using the rational recipe in Supplementary Section V. An exact constrained search on each returns the minimum and maximum loss from the unrestricted optimum. If a known optimum matches the queried row, both endpoints are zero. The residual cap applies after exclusion of all rows that form an incompatible pair with the requirement. A low cap may prevent an exact answer. The script reports this explicitly. The number of branches may grow exponentially. The solver uses the least common multiple of all score denominators, including non-dyadic endpoint scores.

## A short certificate and retrieval from the two case logs

```
python -I -B identification/visible.py identification/observed/rows.json
python -I -B identification/visible.py identification/observed/top4.json
python -I -B identification/visible.py identification/observed/top4.json --allowance 50
python -I -B identification/visible.py identification/observed/top4.json --seen 1166 -467365/1048576
```

The case-specific script takes a compatible log as input. It verifies the two disjoint conflicts, the optimum witnesses and the shared vector using rational inequalities. With no additional information, the top-four log identifies 9 retained conflicts, 82 further conflicts and 28 unresolved rows. IDs are printed in ascending order, independent of hidden scores. The optional last example supplies one score from the archived full record explicitly. This rules out a conflict at 1166 and gives 89 through 116. Repeat --seen with distinct eligible IDs and exact class-1 scores to update the range. The general solver does not rely on this example or read these queries.

## Token probabilities under rowwise normalization

```
python -I -B identification/mass.py
```

This calculation needs only mass.py and observed/top4.json. The five token sequences are in the source. Their lengths are 6, 6, 6, 8 and 7. None is a prefix of another. Replace every unrecorded score by its upper bound, the last visible score in its row. For a name of length L with score bounded by c, put x = -Lc. All x are positive. Summing 1/(1+x+x^2/2) gives a rational upper bound on the sum of the five prefix probabilities. The largest bound is less than 4/5. This establishes compatibility with positive next-token distributions allowed to vary by row. It makes no assertion about outputs realizable with one fixed set of learned weights. Add --check-source to compare the token metadata with record 6 in results/v18/blind_confirm_qwen15.jsonl.

## Checks that use the complete archive

```
python -I -B identification/verify.py
python -I -B identification/verify.py --out regenerated_logs
python -I -B identification/check_price.py
python -I -B identification/check_array.py
```

The first verifies all seven generated files. The second writes copies under a separate root. The third uses the exact round-trip score CSV to check the prefix and threshold certificate. The last uses NumPy and the archived arrays with integer scaling to check the rows independently of CSV parsing. Both implementations refer to the same observations. Use the observed logs to answer queries without reading these checks.

- verified/intervals.csv gives the two prefix-aware integer ranges and the exact full-table answer.
- verified/hidden.csv gives the 28 affected rows, including scores of fourth and fifth place in the comparison with selection information.
- verified/class2.csv records all 119 reference-2 rows and the information that fixes their comparison with class 1.
- verified/prefix.csv contains all 20 ordered prefixes, their boundary margins and the slacks used in Supplementary Table S5.
- verified/certificate.json contains the IDs and exact bounds, including the five rows outside the forced-loss set. The common threshold witness uses a tie on node 431. The strict witness in offsets/certificate.json is for the full table alone.

The regression tests exercise the proof's tie conventions, cap handling, boundary visibility, invariant log fields, rational arithmetic and the prefix depth example. They are software regression checks.
