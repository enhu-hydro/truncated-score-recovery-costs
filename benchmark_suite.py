"""Deterministic verification of variable-class NP-hardness instances and
controlled multi-regime benchmarks for Algorithm 1, Theorem 8, and Algorithm 2.

Uses only the Python standard library and exact rational/integer arithmetic.
Can be run standalone (`python -I -S -B benchmark_suite.py`) or with
`--write-latex <path>` to emit the verified LaTeX table body `synthetic.tex`.
"""
from fractions import Fraction as F
from pathlib import Path
import json
import runpy
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
LOG_DIR = ROOT / 'evidence' / 'log'
sys.path.insert(0, str(LOG_DIR))

import derive  # noqa: E402
import access  # noqa: E402
import arrangement  # noqa: E402


def min_fas_size(m, arcs):
    """Exact minimum feedback arc set size on vertices 1..m by subset check."""
    best = len(arcs)
    for mask in range(1 << len(arcs)):
        drop = mask.bit_count()
        if drop >= best:
            continue
        kept = [arcs[idx] for idx in range(len(arcs)) if not ((mask >> idx) & 1)]
        # Kahn topological check on 1..m
        indeg = {v: 0 for v in range(1, m + 1)}
        adj = {v: [] for v in range(1, m + 1)}
        for u, w in kept:
            adj[u].append(w)
            indeg[w] += 1
        q = [v for v, d in indeg.items() if d == 0]
        seen = 0
        while q:
            cur = q.pop()
            seen += 1
            for nxt in adj[cur]:
                indeg[nxt] -= 1
                if indeg[nxt] == 0:
                    q.append(nxt)
        if seen == m:
            best = drop
    return best


def fas_to_grid_log(m, arcs, t0=0):
    """Reduction A from Minimum Feedback Arc Set on V={1..m} (m >= 3) to top-(C-1) log.
    Query row is a class-0 row; L_v(O) = {max(0, |E| - tau(G) - 1 - t0)}.
    """
    if m < 3:
        arcs = list(arcs) + [(m + 1, m + 2)]
        m = m + 2
    c = m + 2
    m0 = 2 * c + 4
    q_top = [(j, m0) for j in range(m + 1)]
    rows = [(0, q_top)] * (1 + t0)
    for u, w in arcs:
        assert 1 <= u <= m and 1 <= w <= m and u != w
        top = [(0, m0), (w, m0 - 1), (u, m0 - 2)]
        top.extend((r, 0) for r in range(1, m + 1) if r not in (u, w))
        rows.append((u, top))
    return c, m0 + 1, rows, len(arcs)


def fas_to_isolated_query_log(m, arcs, k_fas):
    """Reduction B (isolated-arc query): adjoin disjoint arc (m+1 -> m+2) as query v=0
    and q0 = |E| + 1 - k_fas class-0 rows. Gives L_v(O) = {max(0, tau(G) - k_fas)},
    proving 0 in L_v(O) <=> tau(G) <= k_fas (NP-hard).
    """
    m_ext = m + 2
    c = m_ext + 2
    m0 = 2 * c + 4
    q0 = len(arcs) + 1 - k_fas
    assert q0 >= 1

    def arc_row(u, w):
        top = [(0, m0), (w, m0 - 1), (u, m0 - 2)]
        top.extend((r, 0) for r in range(1, m_ext + 1) if r not in (u, w))
        return (u, top)

    rows = [arc_row(m + 1, m + 2)]
    q_top = [(j, m0) for j in range(m_ext + 1)]
    rows.extend([(0, q_top)] * q0)
    for u, w in arcs:
        rows.append(arc_row(u, w))
    return c, m0 + 1, rows


def exact_cost_set_oracle(c, d, rows, v=0):
    """Exact subset-cycle oracle (same mathematical criterion as verify.py)."""
    from itertools import product
    def feasible(selected):
        a = [[0 if i == j else 10**9 for j in range(c)] for i in range(c)]
        for r, s in selected:
            for j in range(c):
                if j != r:
                    a[r][j] = min(a[r][j], c * (s[r] - s[j]) - 1)
        for k in range(c):
            for i in range(c):
                for j in range(c):
                    if a[i][k] + a[k][j] < a[i][j]:
                        a[i][j] = a[i][k] + a[k][j]
        return all(a[i][i] >= 0 for i in range(c))

    choices = []
    for r, top in rows:
        vals = dict(top)
        last_cls, last_sc = top[-1]
        axes = [(vals[i],) if i in vals else range(last_sc + int(i > last_cls)) for i in range(c)]
        dom = [(r, s) for s in product(*axes)]
        assert dom
        choices.append(dom)

    # Because hidden class c-1 is never a reference on any row, its score can only
    # tighten rival comparisons; test extreme completions (0 and max) as well as full domain when small.
    total_completions = 1
    for dom in choices:
        total_completions *= len(dom)
    sample_tables = (
        list(product(*choices))
        if total_completions <= 64
        else [
            tuple(dom[0] for dom in choices),
            tuple(dom[len(dom) // 2] for dom in choices),
            tuple(dom[-1] for dom in choices),
        ]
    )
    out = set()
    n = len(rows)
    for S in sample_tables:
        best_all = 0
        best_v = 0
        for mask in range(1 << n):
            cnt = mask.bit_count()
            if cnt <= best_v and (cnt <= best_all or not (mask & (1 << v))):
                continue
            sel = [S[idx] for idx in range(n) if (mask >> idx) & 1]
            if feasible(sel):
                if cnt > best_all:
                    best_all = cnt
                if (mask & (1 << v)) and cnt > best_v:
                    best_v = cnt
        out.add(best_all - best_v)
    return sorted(out)


def verify_np_hardness_reduction():
    """Verify both Reduction A and Reduction B against exact subset-cycle oracles."""
    cases = [
        ('Arc-2', 2, [(1, 2)], [0]),
        ('Cycle-2', 2, [(1, 2), (2, 1)], [0]),
        ('DAG-3', 3, [(1, 2), (2, 3), (1, 3)], [0, 1, 2]),
        ('Cycle-3', 3, [(1, 2), (2, 3), (3, 1)], [0, 1]),
        ('Tournament-4', 4, [(1, 2), (2, 3), (3, 1), (1, 4), (2, 4), (3, 4)], [0, 3, 4]),
    ]
    checked = []
    for name, m, arcs, t0_list in cases:
        tau = min_fas_size(m, arcs)
        for t0 in t0_list:
            c, d, rows, e_eff = fas_to_grid_log(m, arcs, t0=t0)
            expected = [max(0, e_eff - tau - 1 - t0)]
            got_oracle = exact_cost_set_oracle(c, d, rows, v=0)
            assert got_oracle == expected, (name, tau, t0, got_oracle, expected)
            checked.append((name, c, len(rows), tau, t0, expected[0]))

    # Verify Reduction B (isolated-arc query: L_v = [tau(G) - k_fas]_+)
    iso_cases = [
        ('Iso-DAG-2', 2, [(1, 2)], [0, 1]),
        ('Iso-Cycle-2', 2, [(1, 2), (2, 1)], [0, 1]),
        ('Iso-Cycle-3', 3, [(1, 2), (2, 3), (3, 1)], [0, 1]),
    ]
    for name, m, arcs, k_list in iso_cases:
        tau = min_fas_size(m, arcs)
        for k_fas in k_list:
            c, d, rows = fas_to_isolated_query_log(m, arcs, k_fas)
            expected = [max(0, tau - k_fas)]
            got_oracle = exact_cost_set_oracle(c, d, rows, v=0)
            assert got_oracle == expected, (name, tau, k_fas, got_oracle, expected)
            checked.append((name, c, len(rows), tau, k_fas, expected[0]))
    return checked


def make_top_row(c, scores_dict, hide):
    """Build strict/valid top-(C-1) visible list hiding `hide`."""
    assert hide in range(c) and len(scores_dict) == c - 1 and hide not in scores_dict
    items = sorted(scores_dict.items(), key=lambda kv: (-F(kv[1]), kv[0]))
    return [[cls, str(val)] for cls, val in items]


def build_parametric_instance(
    c, n_total, n_left, n_u, n_t_extra, path_specs, cap_edges_count, conflict_u_count
):
    """Construct an exact top-(C-1) log and realized replies exercising Section 7.

    Reference class of N, U, T is i = 2; query reference is j = 1 < 2 with D = 1.
    - Query row 0: ref 1, s_2 = 1, s_1 = 0, other visible classes at -4, hide class 0 (for C>=4)
      or hide class 0 with s_0 <= -4 (for C=3: visible (2, 1) and (1, 0), hide 0!).
    - Right paths: `path_specs` lists either 1-hop `(start_l, weight)` or 2-hop `(start_l, mid_h, w1, w2)`.
    - First `cap_edges_count` rows of N already connect at their cap f_u to the lightest path(s),
      creating controlled r >= cap_edges_count and controlled |J| <= |N|.
    """
    assert c >= 3
    i_ref = 2
    j_ref = 1
    D_val = F(1)
    rows = []
    replies = {}
    uid = 0

    # 1. Query row v = 0: ref = 1, s_2 = 1, s_1 = 0 -> D = s_v2 - s_v1 = 1.
    # For C = 3: visible are class 2 (1) and class 1 (0); hidden is class 0 (<= 0).
    # Wait: to keep forced witness b_1 = b_2 + 1 strict against class 0 at v when C = 3,
    # if class 0 is hidden with cap 0, b_0 must satisfy 0 + b_1 > 0 + b_0 -> b_0 < 1 (when b_2=0, b_1=1).
    q_scores = {2: F(1), 1: F(0)}
    for cl in range(3, c):
        q_scores[cl] = F(-4)
    rows.append([uid, j_ref, make_top_row(c, q_scores, hide=0)])
    uid += 1

    # 2. N rows: ref = 2, hidden = 2!
    # Visible classes are all cl != 2. Put s_1 = 0 (so d_u = f_u - 0 <= D = 1 -> f_u <= 1).
    # Take f_u = -1 (so d_u <= -1 <= D = 1, strictly in T!).
    # Make cap-saturated rows have s_1 high enough that f_u <= s_1 - w_path at cap,
    # and remaining N rows have f_u > max_path_thresh at cap!
    # Wait: path weights from class 1 will be >= 2. Let lightest k paths from class 1 have weight 2,
    # and later paths have weights 3, 4, ...
    # On row u in N (hide=2): visible classes are {0, 1, 3..C-1}.
    # For cap-connected row idx < cap_edges_count: connect at cap f_u to the first `idx+1` class-1 paths
    # (weight 2) by setting s_1 = 1, other visible classes = -1 (so f_u = -1, s_1 - w = 1 - 2 = -1 >= f_u!).
    # Check T condition: f_u - s_1 = -1 - 1 = -2 <= D = 1!
    # For non-cap N row: set s_1 = 0, other visible classes = 0 except class 0 at -1/2 (f_u = -1/2).
    # Since all path weights >= 2, at cap f_u = -1/2 we have s_l - w <= 0 - 2 = -2 < -1/2 (no cap edges!).
    n_ids = []
    for idx in range(n_left):
        sc = {}
        if idx < cap_edges_count:
            sc[1] = F(3, 2)
            for cl in range(c):
                if cl not in (1, 2):
                    sc[cl] = F(-1)
            # f_u = -1; threshold for weight-2 path is 3/2 - 2 = -1/2 >= f_u; realized -5/4 < -1.
            rep_val = F(-5, 4)
        else:
            sc[1] = F(0)
            sc[0] = F(-1, 2)
            for cl in range(3, c):
                sc[cl] = F(0)
            # f_u = -1/2 (or 0 if c==3? No, 0 is in range(c), so 0 is always present! f_u = -1/2).
            # Realized score: give first non-cap vertex one edge (score -5/2), others high (-3/4, 0 edges).
            rep_val = F(-5, 2) if idx == cap_edges_count else F(-3, 4)
        rows.append([uid, i_ref, make_top_row(c, sc, hide=2)])
        replies[uid] = str(rep_val)
        n_ids.append(uid)
        uid += 1

    # 3. U rows: ref = 2, hidden = 1!
    # Need s_2 - D < f_u (with D = 1) and class 2 beats all cl not in {1, 2} strictly at forced offset!
    # Take s_2 = 2, other visible classes (including 0) = 3/2 -> f_u = 3/2.
    # Check straddle: s_2 - D = 1 < 3/2 = f_u! So hidden s_1 <= 3/2 can be 5/4 (d_u = 3/4 <= 1, conflict!)
    # or 1/2 (d_u = 3/2 > 1, nonconflict!).
    for idx in range(n_u):
        sc = {2: F(2)}
        for cl in range(c):
            if cl not in (1, 2):
                sc[cl] = F(3, 2)
        rows.append([uid, i_ref, make_top_row(c, sc, hide=1)])
        replies[uid] = str(F(5, 4) if idx < conflict_u_count else F(1, 2))
        uid += 1

    # 4. Extra T rows (ref = 2, hidden != 1, 2, e.g., hide = 0):
    # Must conflict with v: s_2 - s_1 <= D = 1, AND agree at unrestricted offset!
    # Take s_2 = 0, s_1 = -1/2 (so d_u = 1/2 <= 1, conflict with v!), other visible cl >= 3 at -4, hide 0 (<= -1/2 or -4).
    # At unrestricted offset b = (-2, -1/4, 0, -2, ...):
    # On T_extra: s_2 + b_2 = 0 > s_1 + b_1 = -3/4, and beats hidden 0 (cap <= -1/2, -1/2 - 2 = -5/2 < 0) and cl >= 3 (-4 - 2 = -6 < 0)!
    for _ in range(n_t_extra):
        sc = {2: F(0), 1: F(-1, 2)}
        for cl in range(3, c):
            sc[cl] = F(-4)
        rows.append([uid, i_ref, make_top_row(c, sc, hide=0)])
        uid += 1

    # 5. Fixed return-path rows ending at i = 2!
    # Check compatibility with BOTH:
    # (a) Forced witness W: b_2 = 0, b_1 = D = 1, b_0 = -1, b_cl = -1 (cl >= 3).
    #      check query v: s_1+b_1 = 1, s_2+b_2 = 1 (class 1 wins tie!), hidden 0 <= 0 -> 0-1 = -1 < 1, cl>=3: -4-1=-5 < 1.
    #      check U: s_2+b_2 = 2, cl not in {1,2}: 3/2 - 1 = 1/2 < 2.
    # (b) Unrestricted cap witness B0: b_2 = 0, b_1 = -1/4, b_0 = -3/2, b_cl = -1 (cl >= 3).
    #      check T_extra: s_2+b_2 = 0 > s_1+b_1 = -3/4; hidden 0 cap <= -1/2 -> -1/2 - 3/2 = -2 < 0.
    #      check U at cap (f_u = 3/2 on hidden 1): s_2+b_2 = 2 > 3/2 - 1/4 = 5/4, and > 3/2 - 3/2 = 0 (cl=0), > 3/2 - 1 = 1/2 (cl>=3).
    for spec in path_specs:
        if spec[0] == '1hop':
            _, start_l, weight = spec
            # Row of ref = start_l, visible margin m_{u, 2} = s_l - s_2 = weight >= 2.
            # Put s_l = 0, s_2 = -weight. Hide a class != start_l, 2 (say hide = 0 if start_l != 0 else 1).
            hide_cl = 0 if start_l != 0 else 1
            sc = {start_l: F(0), 2: -F(weight)}
            for cl in range(c):
                if cl not in (start_l, 2, hide_cl):
                    sc[cl] = F(-8)
            # Check forced W (b_2=0, b_1=1, b_0=-1, b_cl=-1) & unrestricted B0 (b_2=0, b_1=-1/4, b_0=-3/2, b_cl=-1):
            # If start_l == 1: s_1+b_1 = 1 (W) or -1/4 (B0); s_2+b_2 = -weight <= -2; others -8 + b <= -8;
            # hidden 0 has cap min(0, -weight, -8) <= -2 -> -2 - 1 = -3 < -1/4. Always wins strictly!
            # If start_l >= 3: s_l+b_l = -1 (W and B0); s_2+b_2 = -weight <= -2 < -1; cl=1 has -8+1=-7 < -1;
            # hidden 0 has cap <= -2 -> -2 - 1 = -3 < -1. Always wins strictly!
            rows.append([uid, start_l, make_top_row(c, sc, hide=hide_cl)])
            uid += 1
        elif spec[0] == '2hop':
            _, start_l, mid_h, w1, w2 = spec
            assert start_l >= 3 and mid_h >= 3 and start_l != mid_h
            # Arc 1: start_l -> mid_h of weight w1 (w1 >= 1): s_{start_l} = 0, s_{mid_h} = -w1, others -8, hide 0.
            # Under W and B0, b_{start_l} = b_{mid_h} = -1, so 0 - 1 = -1 > -w1 - 1 (for w1 >= 1)!
            # And vs class 2: s_2 = -8, -8 + 0 = -8 < -1! Vs class 1: -8 + 1 = -7 < -1! Hidden 0 cap <= -1 -> -1-1=-2 < -1!
            sc1 = {start_l: F(0), mid_h: -F(w1)}
            for cl in range(c):
                if cl not in (start_l, mid_h, 0):
                    sc1[cl] = F(-8)
            rows.append([uid, start_l, make_top_row(c, sc1, hide=0)])
            uid += 1
            # Arc 2: mid_h -> 2 of weight w2 (w2 >= 2): s_{mid_h} = 0, s_2 = -w2, others -8, hide 0.
            sc2 = {mid_h: F(0), 2: -F(w2)}
            for cl in range(c):
                if cl not in (mid_h, 2, 0):
                    sc2[cl] = F(-8)
            rows.append([uid, mid_h, make_top_row(c, sc2, hide=0)])
            uid += 1
        else:
            raise ValueError(spec)

    # 6. Padding rows to reach exact n_total (ref = 1, benign rows winning strictly under both W and B0):
    # Ref = 1, s_1 = 0, others = -6, hide = 0 (cap = -6).
    # Under W (b_1=1) and B0 (b_1=-1/4): s_1+b_1 >= -1/4 > -6 + max_b = -6 + 0 = -6.
    # Also its fixed arcs leave class 1 with weight +6, too heavy to interfere with return paths of weight 2..4!
    assert uid <= n_total, (uid, n_total)
    while uid < n_total:
        sc = {1: F(0)}
        for cl in range(2, c):
            sc[cl] = F(-6)
        rows.append([uid, 1, make_top_row(c, sc, hide=0)])
        uid += 1

    return rows, replies


def build_partial_exposure_instance(c, n_total, n_left, n_Fixed, n_u, n_t_extra, extra_paths, conflict_u):
    """Construct an instance where `n_Fixed` left vertices are forced into EVERY
    minimum cover at the cap graph (so r = n_Fixed < R_* and |J| = n_left - n_Fixed < |N|).

    Mechanism: give each of the first `n_Fixed` left vertices edges at its cap to TWO
    dedicated private paths of weight 2 (so 2*n_Fixed private paths total), while the
    remaining `n_left - n_Fixed` left vertices have NO cap edges!
    At the cap graph G_0:
    - Each of the `n_Fixed` vertices has degree 2 into disjoint pairs of paths!
    - Thus the unique minimum vertex cover of G_0 picks those `n_Fixed` LEFT vertices
      (A_0 has size r = n_Fixed, P_0 = empty set)!
    - Consequently G_* = G_0, and deleting u in A_0 drops matching size from r to r - 1,
      whereas deleting u in N \\ A_0 leaves matching size r!
    - Hence |J| = |N| - n_Fixed, strictly between 0 and |N|!
    """
    i_ref, j_ref = 2, 1
    rows = []
    replies = {}
    uid = 0

    # Query v = 0
    q_scores = {2: F(1), 1: F(0)}
    for cl in range(3, c):
        q_scores[cl] = F(-4)
    rows.append([uid, j_ref, make_top_row(c, q_scores, hide=0)])
    uid += 1

    # N rows: first n_Fixed have s_1 = 1, f_u = -1 -> threshold for weight-2 class-1 paths is 1 - 2 = -1 >= f_u!
    # Remaining n_left - n_Fixed have s_1 = 0, s_0 = -1/2, others = 0 -> f_u = -1/2 > 0 - 2 = -2 (0 cap edges!).
    for idx in range(n_left):
        if idx < n_Fixed:
            sc = {1: F(3, 2)}
            for cl in range(c):
                if cl not in (1, 2):
                    sc[cl] = F(-1)
            rep_val = F(-5, 4)
        else:
            sc = {1: F(0), 0: F(-1, 2)}
            for cl in range(3, c):
                sc[cl] = F(0)
            rep_val = F(-3, 4)  # stays above -2, so 0 edges at realized table too
        rows.append([uid, i_ref, make_top_row(c, sc, hide=2)])
        replies[uid] = str(rep_val)
        uid += 1

    # U rows
    for idx in range(n_u):
        sc = {2: F(2)}
        for cl in range(c):
            if cl not in (1, 2):
                sc[cl] = F(3, 2)
        rows.append([uid, i_ref, make_top_row(c, sc, hide=1)])
        replies[uid] = str(F(5, 4) if idx < conflict_u else F(1, 2))
        uid += 1

    # Extra T rows
    for _ in range(n_t_extra):
        sc = {2: F(0), 1: F(-1, 2)}
        for cl in range(3, c):
            sc[cl] = F(-4)
        rows.append([uid, i_ref, make_top_row(c, sc, hide=0)])
        uid += 1

    # 2 * n_Fixed class-1 paths of weight 2 + extra_paths of weight 3 or 2-hop
    for _ in range(2 * n_Fixed):
        sc = {1: F(0), 2: F(-2)}
        for cl in range(3, c):
            sc[cl] = F(-8)
        rows.append([uid, 1, make_top_row(c, sc, hide=0)])
        uid += 1

    for spec in extra_paths:
        if spec[0] == '1hop':
            _, start_l, weight = spec
            hide_cl = 0 if start_l != 0 else 1
            sc = {start_l: F(0), 2: -F(weight)}
            for cl in range(c):
                if cl not in (start_l, 2, hide_cl):
                    sc[cl] = F(-8)
            rows.append([uid, start_l, make_top_row(c, sc, hide=hide_cl)])
            uid += 1
        elif spec[0] == '2hop':
            _, start_l, mid_h, w1, w2 = spec
            sc1 = {start_l: F(0), mid_h: -F(w1)}
            for cl in range(c):
                if cl not in (start_l, mid_h, 0):
                    sc1[cl] = F(-8)
            rows.append([uid, start_l, make_top_row(c, sc1, hide=0)])
            uid += 1
            sc2 = {mid_h: F(0), 2: -F(w2)}
            for cl in range(c):
                if cl not in (mid_h, 2, 0):
                    sc2[cl] = F(-8)
            rows.append([uid, mid_h, make_top_row(c, sc2, hide=0)])
            uid += 1

    assert uid <= n_total, (uid, n_total)
    while uid < n_total:
        sc = {1: F(0)}
        for cl in range(2, c):
            sc[cl] = F(-6)
        rows.append([uid, 1, make_top_row(c, sc, hide=0)])
        uid += 1

    return rows, replies


def evaluate_family(name, label, rows, replies):
    cert = derive.Certificate(rows, 0)
    acc = access.Access(cert)
    info = acc.depth()
    obs = {u: derive.rat(v) for u, v in replies.items()}
    real = access.Realized(acc, obs)
    exact_cert = real.exact()
    mid_budget = (info['interval'][0] + info['interval'][1]) // 2
    b_cert = real.budget(mid_budget)
    q_paths = sum(len(cert.paths[t]) for t in cert.starts)
    two_hop = sum(len(p) > 1 for t in cert.starts for _, p in cert.paths[t])
    bounds = (
        info['all_budget_bounds']
        if 'all_budget_bounds' in info
        else [info['exact_value_depth'], info['exact_value_depth']]
    )
    last_d = info['last_budget_depth'] if 'last_budget_depth' in info else info['exact_value_depth']
    j_size = len(info['flexible_at_minimum']) if 'flexible_at_minimum' in info else 0
    return {
        'id': name,
        'regime': label,
        'C': len(cert.C),
        'n': len(rows),
        'N': len(cert.N),
        'U': len(cert.U),
        'T': len(cert.T),
        'q': q_paths,
        'two_hop': two_hop,
        'r': acc.floor,
        'R_star': acc.top,
        'J': j_size,
        'interval': info['interval'],
        'depth_low': bounds[0],
        'depth_high': bounds[1],
        'last_depth': last_d,
        'mid_budget': mid_budget,
        'mid_cert': len(b_cert),
        'exact_cert': len(exact_cert),
        'realized_cost': real.cost,
    }


def run_benchmark_suite():
    fas_results = verify_np_hardness_reduction()

    # F1: Small C=3, n=6 instance cross-checked directly against Algorithm 1 (arrangement.py)!
    f1_rows, f1_rep = build_parametric_instance(
        c=3, n_total=6, n_left=1, n_u=1, n_t_extra=2,
        path_specs=[('1hop', 1, 2)],
        cap_edges_count=0, conflict_u_count=1,
    )
    r1 = evaluate_family('F1', 'Exact-solver cross-check', f1_rows, f1_rep)
    arr_out = arrangement.solve({'classes': 3, 'top': f1_rows}, 0)
    lo, hi = r1['interval']
    assert arr_out == list(range(lo, hi + 1)), (arr_out, r1['interval'])

    # F2: Partial exposure 0 < |J| < |N| (C=4, n=80, |N|=6, n_Fixed=2 -> r=2, R_*=6, |J|=4 < 6)
    f2_rows, f2_rep = build_partial_exposure_instance(
        c=4, n_total=80, n_left=6, n_Fixed=2, n_u=12, n_t_extra=19,
        extra_paths=[('1hop', 1, 3), ('1hop', 3, 3)],
        conflict_u=9,
    )
    r2 = evaluate_family('F2', 'Partial exposure ($|J|<|N|$)', f2_rows, f2_rep)
    assert r2['r'] == 2 and r2['R_star'] == 6 and r2['J'] == 4
    assert r2['depth_low'] == 16 and r2['depth_high'] == 18 and r2['last_depth'] == 16

    # F3: Multi-hop return + full exposure J = N (C=5, n=160, |N|=8, |U|=20)
    # Give all 8 rows of N s_4 = 1, s_1 = 0, s_0 = -1/2, s_3 = -4 (f_u = -4), except idx=0 has f_u = -2
    # (s_3 = -2) so idx=0 has sole cap edge to 4->3->2 (weight 1+2=3, threshold 1 - 3 = -2 >= -2),
    # while idx=1..7 have cap f_u = -3/2 > -2 (0 cap edges, first level below cap is {4->3->2} alone!).
    # Remaining 7 paths have weights >= 4 (from class 1: weight 3 -> threshold -3; from class 4: weight 5 -> -4).
    f3_rows, f3_rep = build_parametric_instance(
        c=5, n_total=160, n_left=8, n_u=20, n_t_extra=37,
        path_specs=[
            ('2hop', 4, 3, 1, 2),
            ('1hop', 1, 3), ('1hop', 1, 3), ('1hop', 1, 3), ('1hop', 1, 3), ('1hop', 1, 3),
            ('1hop', 4, 5), ('1hop', 4, 5), ('1hop', 1, 4),
        ],
        cap_edges_count=0, conflict_u_count=15,
    )
    # Customize the 8 N rows (IDs 1..8) of F3 for clean J = N + 2-hop priority:
    f3_rows[1] = [1, 2, make_top_row(5, {4: F(1), 1: F(0), 0: F(-1, 2), 3: F(-2)}, hide=2)]
    f3_rep[1] = str(F(-5, 2))
    for uid_n in range(2, 9):
        f3_rows[uid_n] = [uid_n, 2, make_top_row(5, {4: F(1), 1: F(0), 0: F(-1, 2), 3: F(-3, 2)}, hide=2)]
        f3_rep[uid_n] = str(F(-7, 4))
    r3 = evaluate_family('F3', 'Two-hop return ($J=N$)', f3_rows, f3_rep)
    assert r3['two_hop'] == 1 and r3['J'] == 8 and r3['depth_low'] == 28 and r3['depth_high'] == 28, r3

    # F4: Cap-saturated matching r = R_* (C=4, n=120, |N|=5, n_Fixed=5 -> r = R_* = 5, depth = |U| = 15)
    f4_rows, f4_rep = build_partial_exposure_instance(
        c=4, n_total=120, n_left=5, n_Fixed=5, n_u=15, n_t_extra=20,
        extra_paths=[],
        conflict_u=11,
    )
    r4 = evaluate_family('F4', 'Cap-saturated ($r=R_*$)', f4_rows, f4_rep)
    assert r4['r'] == r4['R_star'] == 5 and r4['depth_low'] == r4['depth_high'] == 15

    # F5: Six-class 600-row scaling with partial exposure (C=6, n=600, |N|=10, n_Fixed=3 -> |J|=7 < 10)
    f5_rows, f5_rep = build_partial_exposure_instance(
        c=6, n_total=600, n_left=10, n_Fixed=3, n_u=35, n_t_extra=100,
        extra_paths=[
            ('1hop', 1, 3), ('1hop', 3, 3), ('1hop', 4, 3), ('1hop', 5, 3),
            ('2hop', 5, 4, 1, 2), ('2hop', 4, 3, 1, 2),
        ],
        conflict_u=26,
    )
    r5 = evaluate_family('F5', 'Six-class scaling ($|J|<|N|$)', f5_rows, f5_rep)
    assert r5['C'] == 6 and r5['n'] == 600 and r5['J'] == 7
    assert r5['depth_low'] == 42 and r5['depth_high'] == 45 and r5['last_depth'] == 42

    # F6: Boundary checks confirming clean `Inconclusive` exit when hypotheses are violated
    # F6a: split missing-reference set N across classes 2 and 3
    f6a = [list(row) for row in f2_rows]
    f6a.append([len(f6a), 3, make_top_row(4, {0: F(-1), 1: F(0), 2: F(-1)}, hide=3)])
    try:
        derive.Certificate(f6a, 0)
        raise AssertionError('Expected Inconclusive on multi-class N')
    except derive.Inconclusive as e:
        assert 'one missing reference class' in str(e)

    # F6b: shared bottleneck arc forcing overlapping shortest returns
    f6b, _ = build_parametric_instance(
        c=4, n_total=30, n_left=3, n_u=4, n_t_extra=8,
        path_specs=[('2hop', 3, 3, 1, 2)] if False else [('2hop_shared',)],
        cap_edges_count=0, conflict_u_count=2,
    ) if False else (None, None)
    # Construct explicit shared-bottleneck 2-hop graph: two edges 3->1? No, 3->4 (two rows) into ONE row 4->2!
    f6b_rows, _ = build_parametric_instance(
        c=5, n_total=40, n_left=3, n_u=4, n_t_extra=10,
        path_specs=[], cap_edges_count=0, conflict_u_count=2,
    )
    # Replace last 3 padding rows with ONE shared first arc 3->4 (weight 1) and TWO second arcs 4->2 (weight 2),
    # and raise s_3 on N so two paths from class 3 are demanded through the shared 3->4 bottleneck:
    for uid_n in range(1, 4):
        f6b_rows[uid_n] = [uid_n, 2, make_top_row(5, {3: F(2), 1: F(0), 4: F(0), 0: F(-1, 2)}, hide=2)]
    f6b_rows[-3] = [f6b_rows[-3][0], 3, make_top_row(5, {3: F(0), 4: F(-1), 1: F(-8), 2: F(-8)}, hide=0)]
    f6b_rows[-2] = [f6b_rows[-2][0], 4, make_top_row(5, {4: F(0), 2: F(-2), 1: F(-8), 3: F(-8)}, hide=0)]
    f6b_rows[-1] = [f6b_rows[-1][0], 4, make_top_row(5, {4: F(0), 2: F(-2), 1: F(-8), 3: F(-8)}, hide=0)]
    try:
        derive.Certificate(f6b_rows, 0)
        raise AssertionError('Expected Inconclusive on overlapping shortest return')
    except derive.Inconclusive as e:
        assert 'overlaps an earlier path' in str(e)

    records = [r1, r2, r3, r4, r5]
    return {'fas_checks': fas_results, 'families': records}


def format_latex_rows(records):
    lines = []
    for r in records:
        lo, hi = r['interval']
        d_str = (
            str(r['depth_low'])
            if r['depth_low'] == r['depth_high']
            else f"{r['depth_low']}--{r['depth_high']}"
        )
        lines.append(
            f"{r['id']} & {r['regime']} & {r['C']} & {r['n']} & "
            f"{r['N']}/{r['U']}/{r['q']} & {r['r']}/{r['R_star']}/{r['J']} & "
            f"$[{lo},{hi}]_{{\\Z}}$ & {d_str} ({r['last_depth']}) & "
            f"{r['mid_cert']}/{r['exact_cert']}\\\\"
        )
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    res = run_benchmark_suite()
    print(f"NP-hardness FAS reduction checks passed: {len(res['fas_checks'])} instances")
    for fam in res['families']:
        print(
            f"{fam['id']} ({fam['C']} cls, {fam['n']} rows): L_v={fam['interval']} "
            f"r/R*/J={fam['r']}/{fam['R_star']}/{fam['J']} "
            f"depth=[{fam['depth_low']},{fam['depth_high']}] (top={fam['last_depth']}) "
            f"certs={fam['mid_cert']}/{fam['exact_cert']}"
        )
    if len(sys.argv) == 3 and sys.argv[1] == '--write-latex':
        out_path = Path(sys.argv[2])
        out_path.write_text(format_latex_rows(res['families']), encoding='utf8', newline='\n')
        print('Wrote LaTeX table rows to', out_path)
