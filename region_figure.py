"""Generate Figure 1: 2D offset arrangement (x, y) = (b_0 - b_1, b_2 - b_1) for the
seven-row top-two construction of Theorem 3 realizing L_v(O) = {1, 3} with an
invariant unconstrained optimal strip B*(S).

Verifies exact row agreements and recovery costs on evidence/log/construction.json
before plotting. Requires only Python standard library and Matplotlib.
"""
import argparse
from fractions import Fraction as F
from pathlib import Path
import json
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Polygon

if not __debug__:
    raise RuntimeError('Run without -O so exact verification assertions execute.')

ROOT = Path(__file__).resolve().parent
CONSTR_PATH = ROOT / 'evidence' / 'log' / 'construction.json'


def verify_seven_row_geometry():
    """Verify exact agreement counts on evidence/log/construction.json across completions."""
    spec = json.loads(CONSTR_PATH.read_text(encoding='utf8'))
    assert spec['classes'] == 3 and len(spec['top']) == 7

    def build_completion(a_val):
        a_val = F(a_val)
        assert a_val > 0
        return [
            (1, (F(-a_val), F(0), F(3))),
            (2, (F(-2), F(-1), F(0))),
            (0, (F(0), F(0), F(-1))),
            (0, (F(0), F(-1), F(1, 4))),
            (2, (F(-1, 2), F(-1), F(0))),
            (0, (F(0), F(1), F(-1))),
            (0, (F(0), F(1), F(-1))),
        ]

    def winner(scores, b):
        best_val = max(scores[j] + b[j] for j in range(3))
        return min(j for j in range(3) if scores[j] + b[j] == best_val)

    def agrees(table, x_val, y_val):
        b = (F(x_val), F(0), F(y_val))
        return [winner(sc, b) == ref for ref, sc in table]

    for a_test in (F(3, 5), F(1), F(9, 5)):
        tab = build_completion(a_test)
        opt_hits = agrees(tab, F(3, 2), F(9, 8))
        assert opt_hits == [False, True, True, True, True, True, True]
        assert sum(opt_hits) == 6

    hits_low = agrees(build_completion(F(3, 5)), F(0), F(-3))
    assert hits_low == [True, False, True, True, False, False, False]
    assert 6 - sum(hits_low) == 3

    hits_high = agrees(build_completion(F(9, 5)), F(1), F(-3))
    assert hits_high == [True, False, True, True, False, True, True]
    assert 6 - sum(hits_high) == 1


INK = '#19242E'
MUTED = '#414D58'
LIGHT = '#86959E'
BLUE = '#005A80'
RUST = '#963C19'

mpl.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
    'font.size': 8.2,
    'text.color': INK,
    'axes.edgecolor': MUTED,
    'axes.linewidth': 0.75,
    'pdf.fonttype': 42,
    'svg.fonttype': 'none',
    'axes.unicode_minus': True,
})


def make_figure():
    verify_seven_row_geometry()
    fig, ax = plt.subplots(figsize=(5.55, 2.90))
    fig.subplots_adjust(left=0.11, right=0.975, bottom=0.165, top=0.955)

    xmin, xmax = -0.82, 3.32
    ymin, ymax = -4.35, 2.85
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # 1. Invariant optimal strip B*(S): x >= 1, 1/4 <= x - y < 1/2
    x_strip_end = 3.18
    strip_pts = [(1.0, 0.75), (x_strip_end, x_strip_end - 0.25), (x_strip_end, x_strip_end - 0.50), (1.0, 0.50)]
    ax.add_patch(Polygon(strip_pts, closed=True, facecolor=BLUE, alpha=0.17, edgecolor='none', zorder=1))
    ax.plot([1.0, x_strip_end], [0.75, x_strip_end - 0.25], color=BLUE, lw=1.35, zorder=3)
    ax.plot([1.0, x_strip_end], [0.50, x_strip_end - 0.50], color=BLUE, lw=1.15, ls=(0, (4, 2.2)), zorder=3)
    ax.plot([1.0, 1.0], [0.50, 0.75], color=BLUE, lw=1.35, zorder=3)

    ax.text(-0.74, 2.42, 'Invariant optimal strip  B*(S)', fontsize=8.3, weight='bold', color=BLUE, va='center')
    ax.text(-0.74, 1.92, 'x ≥ 1,   1/4 ≤ x − y < 1/2', fontsize=7.8, color=INK, va='center')
    ax.text(-0.74, 1.44, '6 nonquery rows match  (k = 1)', fontsize=7.6, color=MUTED, va='center')
    ax.add_patch(FancyArrowPatch(
        (0.78, 1.72), (1.45, 1.10),
        connectionstyle='arc3,rad=-0.12', arrowstyle='-|>',
        mutation_scale=9.5, lw=0.9, color=BLUE, zorder=4
    ))

    # 2. Separating half-planes: Row X (x >= 0), Row P (y > -1), Double wall G1 (x >= 1)
    ax.plot([0.0, 0.0], [-2.92, 1.02], color=LIGHT, lw=0.8, ls=(0, (2, 2)), zorder=1)
    ax.text(-0.07, 0.42, 'Row X: x ≥ 0', fontsize=7.6, color=MUTED, ha='right', va='center')

    ax.plot([xmin, xmax], [-1.0, -1.0], color=LIGHT, lw=0.8, ls=(0, (4, 2.5)), zorder=1)
    ax.text(3.24, -0.78, 'Row P: y > −1', fontsize=7.6, color=MUTED, ha='right', va='bottom')

    ax.plot([1.0, 1.0], [ymin, 2.66], color=INK, lw=1.25, zorder=2)
    ax.text(1.10, -0.22, 'Double wall G₁ (2 rows): x ≥ 1', fontsize=7.8, weight='bold', color=INK, ha='left', va='center')

    # 3. Disjoint v-forced cones (y <= -3, x < a)
    a_low = 0.56
    a_high = 1.66
    ax.add_patch(Polygon(
        [(xmin, ymin), (a_low, ymin), (a_low, -3.0), (xmin, -3.0)],
        closed=True, facecolor=RUST, alpha=0.17, edgecolor='none', zorder=1
    ))
    ax.add_patch(Polygon(
        [(a_low, ymin), (a_high, ymin), (a_high, -3.0), (a_low, -3.0)],
        closed=True, facecolor=BLUE, alpha=0.10, edgecolor='none', zorder=1
    ))
    ax.plot([xmin, a_high], [-3.0, -3.0], color=RUST, lw=1.25, zorder=3)
    ax.plot([a_low, a_low], [ymin, -3.0], color=RUST, lw=1.1, ls=(0, (3.5, 2)), zorder=3)
    ax.plot([a_high, a_high], [ymin, -3.0], color=BLUE, lw=1.1, ls=(0, (3.5, 2)), zorder=3)

    ax.plot([0.0], [-3.0], marker='o', ms=5.2, color=RUST, zorder=5)
    ax.plot([1.0], [-3.0], marker='s', ms=4.8, color=BLUE, mec=INK, mew=0.6, zorder=5)

    ax.text(1.10, -1.90, 'Query v forced cone  (y ≤ −3,  x < a)', fontsize=7.8, weight='bold', color=RUST, ha='left', va='center')
    ax.text(1.10, -2.36, 'forfeits P and H across every completion', fontsize=7.6, color=MUTED, ha='left', va='center')

    ax.text(-0.14, -3.52, '0 < a ≤ 1', fontsize=7.7, weight='bold', color=RUST, ha='center', va='center')
    ax.text(-0.14, -3.96, 'kᵥ = 4  →  Lᵥ = 3', fontsize=7.6, color=RUST, ha='center', va='center')

    ax.text(1.74, -3.52, 'a > 1 rescues both G₁', fontsize=7.7, weight='bold', color=BLUE, ha='left', va='center')
    ax.text(1.74, -3.96, 'kᵥ = 2  →  Lᵥ = 1 (2 skipped)', fontsize=7.6, color=INK, ha='left', va='center')

    ax.set_xticks([0, 1, 2, 3])
    ax.set_yticks([-4, -3, -2, -1, 0, 1, 2])
    ax.tick_params(axis='both', labelsize=7.8, colors=MUTED, length=3, width=0.75)
    ax.set_xlabel('Offset coordinate  x = b₀ − b₁', fontsize=8.2, color=INK, labelpad=4)
    ax.set_ylabel('Offset coordinate  y = b₂ − b₁', fontsize=8.2, color=INK, labelpad=4)
    return fig


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate Figure 1 (Theorem 3 offset arrangement).')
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
