# Attainable recovery costs from truncated score tables

Offline verification and replication archive accompanying the *Discrete Optimization* manuscript by En Hu.

## Quick start

Run all commands from the root of this extracted archive with Python assertions enabled (do not pass `-O`). To verify every file digest and execute all exact rational, finite-grid, hardness-reduction, synthetic-benchmark, and ordinary-log certificate checks using only the Python standard library (Python 3.10 or newer), run:

    python -I -B reproduce.py --stdlib

To also replay the archived NumPy score arrays and regenerate all 21 CSV ledgers, LaTeX table bodies, and vector PDF figures from scratch, install the NumPy and Matplotlib versions listed in `evidence/requirements.txt` and pass a fresh target directory that does not yet exist:

    python -I -B reproduce.py rebuilt

Both routes operate completely offline against local files; neither downloads model weights nor retrains neural networks. The full replay was verified on Python 3.14 against the dependency pins in `evidence/requirements.txt`.

## Individual proof and certificate checks

- `python -I -S -B evidence/log/arrangement.py five.json 0`
  Evaluates Algorithm 1 on the five-row top-two construction of Theorem 2 and returns `[1, 3]` from the truncated input alone.
- `python -I -S -B evidence/log/arrangement.py evidence/log/construction.json 0`
  Evaluates Algorithm 1 on the seven-row construction of Theorem 3, returning `[1, 3]` on a log whose unconstrained optimal offset region is invariant across all completions.
- `python -I -S -B grid.py 3 5 10`
  Runs the finite-grid lattice solver of Theorem 8 on the ten-row, five-level parity staircase plotted in Figure 3, returning `[0, 2, 4, 6, 8]`. Inside `grid.py`, `solve(C, D, rows, v)` accepts a zero-based query index `v` and rows formatted as `(reference, [(class, score), ...])` in tie-broken descending score order over grid levels `0, ..., D - 1` (intended for small exact checks because the representative lattice scales exponentially with `C`).
- `python -I -B region_figure.py region.pdf` and `python -I -B exposure_figure.py exposure.pdf`
  Verify and plot the two-dimensional offset arrangement of Figure 1 (from `evidence/log/construction.json`) and the partial-versus-full bipartite exposure graphs of Figure 4 (from `benchmark_suite.py` and `evidence/log/ordinary.json`).
- `python -I -S -B verify.py`
  Cross-checks both continuous `{1, 3}` witnesses, tests `grid.py` against an exhaustive completion-and-subset cycle oracle across eight edge cases (including simultaneous row-and-level minimality), and runs `benchmark_suite.py` to verify sixteen minimum feedback-arc-set reduction instances (covering both reductions of Theorem 9) alongside the five parametric synthetic matching regimes (`F1` through `F5`) reported in Table 2 and two `Inconclusive` boundary cases.
- `python -I -S -B evidence/log/derive.py evidence/log/ordinary.json 431`
  Builds the static-log bipartite matching certificate of Proposition 10 for row 431 without reading any fifth-place scores, certifying the attainable interval `[79, 117]`.
- `python -I -S -B evidence/log/access.py evidence/log/ordinary.json 431 evidence/log/nine.json evidence/log/thirty.json --budget 100`
  Computes worst-case online decision-tree lookup depths from the ordinary log alongside minimum offline certificates from the archived fifth-place disclosures (`22` cells for budget `100`, `38` cells for the exact cost `112`).

## Archive layout and numbering map

The subdirectory `evidence/` preserves the frozen upstream release together with its 87-file input protocol lock (`PACKAGE_SHA256_LOCK.json`) and 170-file SHA-256 manifest (`evidence/SHA256SUMS.txt`). Relative paths cited in the manuscript and supplement beginning with `log/`, `derived/`, `offsets/`, `results/`, or `identification/` resolve inside `evidence/`. Because historical `README.md` files inside `evidence/` are sealed by that upstream manifest, they retain an earlier section numbering:

- Current manuscript sequence: Lemma 1, Theorems 2 through 9, Proposition 10, and Theorem 11; Tables 1 through 4 in the main text and Table A.5 in Appendix A.
- Former Supplementary Sections I and II correspond to Appendices A and B; former Sections III and IV correspond to Supplementary Sections S1 and S2 together with Appendices C and D; former Sections V through VIII correspond to Supplementary Sections S3 through S6; and former Tables S2 through S10 correspond to Supplementary Tables S1 through S9.
- Figures 1 through 5 in the manuscript correspond to `rebuilt/paper/figures/region.pdf`, `paths.pdf`, `grid.pdf`, `exposure.pdf`, and `lookups.pdf` (an earlier comparison panel `sets.pdf` is still emitted during full replay to satisfy upstream provenance hashes, though it is unused in the present article).

As stated in the manuscript's AI disclosure, OpenAI Codex assisted with manuscript review and code checking, and Google Gemini assisted with language polishing and figure formatting and layout refinements, with every plotted value computed deterministically by the scripts above and all AI-assisted material reviewed by the author. The archived evaluation arrays predate these editorial revisions; hash checks verify internal byte-level consistency rather than external timestamp notarization, and redistribution remains subject to the terms of the upstream graph datasets and pretrained language models documented in `evidence/README.md`.
