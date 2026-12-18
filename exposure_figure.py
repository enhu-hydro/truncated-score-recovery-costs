"""Generate Figure 4: Side-by-side comparison of partial online exposure (|J| < |N|
on synthetic benchmark F2) versus full pivotal exposure (J = N on archived row 431)
in the bipartite matching graph of Proposition 10 and Theorem 11.

Computes both bipartite structures directly from benchmark_suite.py and
evidence/log/ordinary.json via derive.py and access.py. Requires only Python
standard library and Matplotlib.
"""
import argparse
from fractions import Fraction as F
from pathlib import Path
import json
import runpy
import sys
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt

if not __debug__:
    raise RuntimeError('Run without -O so exact verification assertions execute.')

ROOT = Path(__file__).resolve().parent
LOG_DIR = ROOT / 'evidence' / 'log'
sys.path.insert(0, str(LOG_DIR))

import derive  # noqa: E402
import access  # noqa: E402


def compute_panels():
    # Panel a: Synthetic partial-exposure family F2
    bmod = runpy.run_path(str(ROOT / 'benchmark_suite.py'))
    f2_rows, _ = bmod['build_partial_exposure_instance'](
        4, 80, 6, 2, 12, 19, [('1hop', 1, 3), ('1hop', 3, 3)], 9
    )
    cert_f2 = derive.Certificate(f2_rows, 0)
    acc_f2 = access.Access(cert_f2)
    info_f2 = acc_f2.depth()
    j_f2 = set(info_f2['flexible_at_minimum'])
    n_f2 = sorted(cert_f2.N)
    assert n_f2 == [1, 2, 3, 4, 5, 6]
    assert acc_f2.floor == 2 and acc_f2.top == 6
    assert sorted(j_f2) == [3, 4, 5, 6]
    assert info_f2['all_budget_bounds'] == [16, 18] and info_f2['last_budget_depth'] == 16

    right_f2 = acc_f2.right
    idx_f2 = {key: idx for idx, key in enumerate(right_f2)}
    paths_f2 = [(l, int(cert_f2.paths[l][i][0]), cert_f2.paths[l][i][1]) for l, i in right_f2]
    assert len(paths_f2) == 6
    gstar_f2 = access.expandable(acc_f2.cap, acc_f2.levels)
    assert gstar_f2 == acc_f2.cap
    cap_f2 = {u: {idx_f2[e] for e in acc_f2.cap[u]} for u in n_f2}

    # Panel b: Archived 512-row ordinary log at query 431 under pivotal witness
    obs431 = json.loads((LOG_DIR / 'ordinary.json').read_bytes())
    cert_431 = derive.Certificate(obs431, 431)
    acc_431 = access.Access(cert_431)
    info_431 = acc_431.depth()
    assert len(cert_431.N) == 9 and acc_431.floor == 1 and acc_431.top == 9
    assert len(info_431['flexible_at_minimum']) == 9
    assert info_431['all_budget_bounds'] == [39, 39]

    right_431 = acc_431.right
    idx_431 = {key: idx for idx, key in enumerate(right_431)}
    paths_431 = [(l, cert_431.paths[l][i][0], cert_431.paths[l][i][1]) for l, i in right_431]
    assert len(paths_431) == 11 and tuple(paths_431[0][2]) == (21775,)

    cap_431 = {u: {idx_431[e] for e in acc_431.cap[u]} for u in cert_431.N}
    piv_scores = {u: cert_431.f[u] - F(1, 2048) for u in cert_431.N}
    piv_scores[1354] = cert_431.f[1354] - F(1, 16)
    piv_431 = {
        u: {idx_431[e] for e, t in acc_431.breaks[u].items() if piv_scores[u] <= t}
        for u in cert_431.N
    }
    assert cap_431[19131] == {0} and sum(len(v) for v in cap_431.values()) == 1
    assert piv_431[19131] == {0} and piv_431[1354] == {0} and sum(len(v) for v in piv_431.values()) == 2

    return (n_f2, j_f2, paths_f2, cap_f2), (sorted(cert_431.N), paths_431, cap_431, piv_431, cert_431.r)


INK = '#19242E'
MUTED = '#414D58'
LIGHT = '#86959E'
BLUE = '#005A80'
RUST = '#963C19'

mpl.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
    'font.size': 8.0,
    'text.color': INK,
    'pdf.fonttype': 42,
    'svg.fonttype': 'none',
    'axes.unicode_minus': True,
})


def make_figure():
    f2_data, q431_data = compute_panels()
    n_f2, j_f2, paths_f2, cap_f2 = f2_data
    n_431, paths_431, cap_431, piv_431, ref_map = q431_data

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.50, 3.12))
    fig.subplots_adjust(left=0.02, right=0.985, bottom=0.04, top=0.865, wspace=0.08)

    for panel, letter, title in [
        (ax, 'a', 'Partial exposure: F2  (|J| = 4 < |N| = 6)'),
        (bx, 'b', 'Full exposure: row 431  (|J| = 9 = |N|)'),
    ]:
        panel.set_xlim(0, 100)
        panel.set_ylim(0, 100)
        panel.set_axis_off()
        panel.annotate(
            letter, xy=(0, 1), xycoords='axes fraction',
            xytext=(2, 8), textcoords='offset points',
            fontsize=9.2, weight='bold', color=INK, ha='left', va='bottom'
        )
        panel.annotate(
            title, xy=(0, 1), xycoords='axes fraction',
            xytext=(16, 8), textcoords='offset points',
            fontsize=8.2, weight='bold', color=INK, ha='left', va='bottom'
        )

    # --- Panel a: F2 (6 left nodes, 6 right paths) ---
    ax.text(23, 95, 'N  (6 rows)', fontsize=7.8, weight='bold', color=MUTED, ha='center', va='center')
    ax.text(72, 95, 'Paths  (q = 6)', fontsize=7.8, weight='bold', color=MUTED, ha='center', va='center')

    xl_a, xr_a = 26.0, 68.0
    yl_a = [83, 70, 53, 41, 29, 17]
    yr_a = [85, 73, 61, 49, 32, 18]

    for idx_u, u in enumerate(n_f2):
        for p_idx in sorted(cap_f2[u]):
            ax.plot([xl_a + 2.3, xr_a - 2.3], [yl_a[idx_u], yr_a[p_idx]], color=BLUE, lw=1.25, zorder=2)

    SUB = str.maketrans('0123456789', '₀₁₂₃₄₅₆₇₈₉')
    for idx_u, u in enumerate(n_f2):
        in_j = u in j_f2
        ax.plot(
            [xl_a], [yl_a[idx_u]], marker='o', ms=6.2,
            mfc='white' if in_j else MUTED,
            mec=RUST if in_j else MUTED,
            mew=1.35 if in_j else 0.8, zorder=4
        )
        u_sub = str(u).translate(SUB)
        tag = f'u{u_sub} ∈ J' if in_j else f'u{u_sub} ∈ A₀'
        ax.text(xl_a - 4.0, yl_a[idx_u], tag, fontsize=7.6, color=RUST if in_j else MUTED,
                weight='bold' if in_j else 'normal', ha='right', va='center')

    for p_idx, (st, w_int, _) in enumerate(paths_f2):
        has_cap = any(p_idx in cap_f2[u] for u in n_f2)
        ax.plot(
            [xr_a], [yr_a[p_idx]], marker='s', ms=5.4,
            mfc='white', mec=BLUE if has_cap else LIGHT, mew=1.2, zorder=4
        )
        p_sub = str(p_idx + 1).translate(SUB)
        ax.text(xr_a + 3.8, yr_a[p_idx], f'P{p_sub} ({st}→2, w={w_int})',
                fontsize=7.3, color=INK if has_cap else MUTED, ha='left', va='center')

    ax.text(50, 4.2, 'A₀ locks r = 2;  top-budget depth |U| + |J| = 16 < 18',
            fontsize=7.5, color=INK, ha='center', va='center')

    # --- Panel b: Row 431 pivotal graph (9 left nodes, 11 right paths) ---
    bx.text(21, 95, 'N  (all 9 ∈ J)', fontsize=7.8, weight='bold', color=RUST, ha='center', va='center')
    bx.text(68, 95, 'Paths  (q = 11)', fontsize=7.8, weight='bold', color=MUTED, ha='center', va='center')

    ordered_431 = [19131, 1354] + [u for u in n_431 if u not in (19131, 1354)]
    xl_b, xr_b = 24.0, 58.0
    yl_b = [85 - i * 8.6 for i in range(9)]
    yr_b = [86 - j * 7.0 for j in range(11)]

    bx.plot([xl_b + 2.2, xr_b - 2.2], [yl_b[0], yr_b[0]], color=BLUE, lw=1.35, zorder=3)
    bx.plot([xl_b + 2.2, xr_b - 2.2], [yl_b[1], yr_b[0]], color=RUST, lw=1.25, ls=(0, (3.5, 2)), zorder=3)

    for idx_u, u in enumerate(ordered_431):
        bx.plot([xl_b], [yl_b[idx_u]], marker='o', ms=5.5, mfc='white', mec=RUST, mew=1.25, zorder=4)
        bx.text(xl_b - 3.6, yl_b[idx_u], str(u), fontsize=7.2, color=RUST if u in (19131, 1354) else INK,
                weight='bold' if u in (19131, 1354) else 'normal', ha='right', va='center')

    for p_idx, (st, _, row_seq) in enumerate(paths_431):
        is_cover = (p_idx == 0)
        bx.plot(
            [xr_b], [yr_b[p_idx]], marker='s', ms=5.4 if is_cover else 4.5,
            mfc=BLUE if is_cover else 'white',
            mec=BLUE if is_cover else LIGHT, mew=1.1, zorder=4
        )
        cls_chain = '→'.join(str(ref_map[r]) for r in row_seq) + '→2'
        ids_txt = ','.join(str(r) for r in row_seq)
        bx.text(
            xr_b + 3.4, yr_b[p_idx], f'{cls_chain} ({ids_txt})',
            fontsize=6.8, color=BLUE if is_cover else MUTED,
            weight='bold' if is_cover else 'normal', ha='left', va='center'
        )

    bx.text(47.5, 4.2, 'Shared cover 21775 gives r = 1, J = N;  all 39 lookups forced',
            fontsize=7.4, color=INK, ha='center', va='center')

    return fig


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate Figure 4 (partial vs full exposure bipartite graphs).')
    parser.add_argument('output', type=Path)
    parser.add_argument('--extra', type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig = make_figure()
    fig.savefig(args.output, metadata={'Creator': None, 'Producer': None, 'CreationDate': None, 'ModDate': None})
    if args.extra:
        args.extra.mkdir(parents=True, exist_ok=True)
        stem = args.output.stem
        fig.savefig(args.extra / f'{stem}.pdf', metadata={'Creator': None, 'Producer': None, 'CreationDate': None, 'ModDate': None})
        fig.savefig(args.extra / f'{stem}.svg', metadata={'Date': None, 'Creator': None})
        fig.savefig(args.extra / f'{stem}.tiff', dpi=600)
    plt.close(fig)
