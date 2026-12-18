# Which Recovery Costs Are Consistent With a Classifier’s Top-K Scores?

This offline archive separates incomplete-log inference from full-score verification. Run commands from its root with Python 3.10 or later and assertions enabled. Do not use `-O`. The standard-library computations need neither a network connection nor a model. The original observations predate the present analysis.

## Two short computations

Only the specified program and JSON file are required for each command.

```text
python -I -S -B log/arrangement.py log/construction.json 0
python -I -S -B log/derive.py log/ordinary.json 431
```

The first prints the list of attainable costs `[1, 3]`. Two is absent. The second finds the 11 paths and 13 retained prefix choices of a matching certificate without receiving their IDs. It gives the inclusive integer ranges `(2, 10)` for the minimum misses, `(89, 119)` with the requirement, and `(79, 117)` for the difference. It uses no fifth scores. It may decline an input outside its sufficient conditions. The general solver is for small logs. It uses exact face enumeration with potentially very high cost and should not be used to replay the 512-row example.

## How many scores must be read?

With both programs `log/access.py` and `log/derive.py`, the first command below needs only the ordinary log. It finds the worst-case depth of 39 for every ambiguous integer budget. The second receives the realized replies on the two relevant groups. It selects minimum certificates of sizes 38 for the exact cost and 22 for the decision at 100. A verifier holding only the log cannot assume access to this selection.

```text
python -I -S -B log/access.py log/ordinary.json 431
python -I -S -B log/access.py log/ordinary.json 431 log/nine.json log/thirty.json --budget 100
```

## Additional information, one cell at a time

Every file following the query ID adds only its listed values. Each list gives pairs of node ID and exact fifth-place score. These queries require no other inputs.

```text
python -I -S -B log/derive.py log/ordinary.json 431 log/nine.json
python -I -S -B log/derive.py log/ordinary.json 431 log/examples/actual_22.json
python -I -S -B log/derive.py log/ordinary.json 431 log/examples/actual_38.json
python -I -S -B log/derive.py log/ordinary.json 431 log/nine.json log/thirty.json
```

The successive cost ranges are 87–117, 101–117, 112–112 and 112–112. The two actual subsets are certificates chosen with the original values known. The files beginning with `constructed` are proof witnesses for the worst-case argument. They give 100–101 after 38 specified responses and 101–101 after all 39. They are not model observations.

The distinction between records matters. The files in `identification/observed/` include complete rows selected by reference-margin prefixes. That directory's `top4.json` has 38 such rows and provides an interval of 89–117. It is not the ordinary log. The same 38 fifth scores given without the lists imply 83–117. See Supplementary Section V and `identification/README.md`.

## Verification and rebuild

```text
python -I -S -B log/run_checks.py
python -I -S -B run_all.py --standard-only
python -I -B run_all.py --out regenerated
```

Choose one level. The third includes the other two. Use a new output directory. For the last command use an environment with NumPy and Matplotlib. The pinned versions in `requirements.txt` describe the checked Python 3.14 environment. The standard-library entry points have no numerical-package dependency. An existing output directory is refused. No training command is part of the replay.

- `log/run_checks.py` first checks the mathematical examples, then the ordinary log with no replies, then the separate reply files. It starts isolated interpreters, rejects writes and connections, and checks data inputs against each command's list. This is a guard against accidental dependencies, not a security boundary. Its final stage reads the score CSV and the richer log to verify provenance.
- `run_all.py` first verifies the release manifest. It then runs the log checks, the complete-score verification and the prefix checks. `--standard-only` stops there. Otherwise it also runs the independent NumPy checks and the archived replay, including its 87 input hashes and 21 derived CSV files.
- With `--out`, the program writes recreated regular inputs under `log/`, archived CSVs under `derived/` and `offsets/`, prefix-aware files under `selection/`, and paper tables and vector figures under `paper/`. Numerical table bodies use the verified score and replay files. Several small constructions and statement tables are typeset directly in the article sources.
- For only the figures and typeset numerical bodies, use `python -I -B exhibits.py regenerated_figures`. For SVG and 600 dpi TIFF add `--extra separate_images`. Matplotlib uses its own DejaVu Sans font. PDF bytes may vary by platform and library versions.

## Where the evidence lives

| Files | Scope |
|---|---|
| `log/arrangement.py`, `construction.json`, `check_arrangement.py` in the same folder | Exact computation on small logs, including open bounds and equality faces. See the local README for arbitrary inputs. |
| `log/gaps.py`, `log/distinct.py` | Independent cycle projections for finite constructions. |
| `log/derive.py` | Discover and check an ordinary-log certificate. The path prefix counts here describe a cover during calculation. They are not extra data in the log. |
| `log/matching.py`, `log/check_integer.py` | Check proposed paths, distance profiles, pivotal assignments and a separate integer lower bound. |
| `log/verify.py` | The modes `plain`, `reference` and `actual` use increasingly informative records. `plain` also checks a mass bound with the given string lengths. |
| `log/provenance.py` | Recreate the 2,048 visible scores and 9 + 30 lookups from `offsets/records.csv`. |
| `offsets/` | Complete-table solver, integer witnesses and archived arrays cross-check. The two optimal output vectors recover 5,118 of 5,120 probe decisions across the ten tables. Both give 3,430 task hits. |
| `identification/` | Selection-aware partial logs, endpoints, retrieval and token IDs. |
| `derived/`, `results/`, `replay.py` | Input records, stage and overlap information, probe and task counts, original comparisons. Results at step 64 and early development records are retained. |

The two scripts named `derive.py` have different inputs. Use `log/derive.py` on the ordinary top list and `offsets/derive.py` on a complete CSV. Run `python -I -S -B offsets/derive.py --require Q-Amazon-s5 431` for the full-table forced optimum. Query IDs use the graph's original indexing.

## Historical code and limitations

The two protocol files describe earlier internal plans. Hashes identify the supplied records without dating the plans. Counts use the stage marked audit. PubMed split 3 is a separate control. The two models reuse test nodes. The logging study is retrospective, and the original table is analyzed as stored. In `derived/metrics.csv` the reference decisions and task labels are different targets. The files on static or learned mixtures refer to separate historical comparisons and are outside the log certificate.

The original entry points include `run_v18_blind_confirm_gpu.py` and `run_rlvr_v17_direct_vs_learned_gpu.py` with their imported helpers. They are supplied for inspection. Historical scripts may refer to earlier directory layouts or resources not distributed here. Recreating training requires graph files, model and tokenizer snapshots, accelerator libraries and other inputs external to the archive. The offline commands above check counts, proofs and provenance on the stored observations. They cannot establish independent training provenance, the frequency of these cases, or joint realizability under one model.

OpenAI ChatGPT (Codex) assisted in preparing the mathematical analysis, programs, regression tests, figures and documentation.
