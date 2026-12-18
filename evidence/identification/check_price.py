"""Check the fixed-log certificates for Qwen on Amazon-Ratings.

Run with Python 3.10+ and no dependencies. Reads offsets/records.csv by default. Only the frozen CSV is read.
No alternative model runs, optimization software or network are needed.
"""
import argparse
import csv
import hashlib
import io
import json
from fractions import Fraction as F
from pathlib import Path
from zipfile import ZipFile


FROZEN = "ca300193c1c35f830387244aef229077fa227664ed184fe7e64063655049c0af"
NESTED = "01_Review/Replication.zip"
TABLE = "offsets/records.csv"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_frozen(path):
    if path.suffix.lower() == ".csv":
        data = path.read_bytes()
    else:
        with ZipFile(path) as outer:
            if NESTED in outer.namelist():
                with ZipFile(io.BytesIO(outer.read(NESTED))) as inner:
                    data = inner.read(TABLE)
            else:
                data = outer.read(TABLE)
    require(hashlib.sha256(data).hexdigest() == FROZEN, "Unexpected score table")
    scores, ref = {}, {}
    for row in csv.DictReader(io.StringIO(data.decode("utf-8-sig"))):
        if row["condition"] != "Q-Amazon-s5":
            continue
        u = int(row["node_id"])
        require(u not in ref, "Duplicate row")
        ref[u] = int(row["probe_class"])
        # The archive exports round-trip strings of stored binary floats.
        scores[u] = tuple(F.from_float(float(row[f"s{i}"])) for i in range(5))
    require(len(scores) == 512, "Row count")
    return scores, ref


def certify(s, r):
    ids, classes = set(s), range(5)
    v = 431
    require(r[v] == 1 and all(len(set(s[u])) == 5 for u in ids), "Target or ranking")

    def margin(u, j):
        return s[u][r[u]] - s[u][j]

    def errors(offset):
        # max returns the first class in case of a tie.
        return {u for u in ids if max(classes, key=lambda j: s[u][j]+offset[j]) != r[u]}

    groups = {i: {u for u in ids if r[u] == i} for i in classes}
    lists = {(i, j): sorted(groups[i], key=lambda u: (margin(u, j), u))
             for i in classes for j in classes if i != j}
    require(all(margin(p[2], j) < margin(p[3], j)
                for (i, j), p in lists.items()), "Ambiguous prefix")
    H = {u for p in lists.values() for u in p[:3]}
    require([len(H & groups[i]) for i in classes] == [8, 9, 9, 5, 7], "H2")
    pairs = [(v, 12017), (21775, 19131)]
    require(len({u for pair in pairs for u in pair}) == 4, "Pair packing")
    for u, w in pairs:
        require({u,w} <= H and r[u] != r[w] and
                margin(u, r[w])+margin(w, r[u]) < 0, "Conflict")
    for integer_offset, other in [
        ((-119, -46, 0, -164, -76), 19131),
        ((-120, -67, 0, -173, -85), 21775),
    ]:
        require(errors(tuple(F(x, 1000) for x in integer_offset)) == {v, other},
                "Unconstrained witness")

    threshold = -margin(v, 2)
    require(threshold == F(2978537, 33554432), "Threshold")
    b = (F(-1,10), threshold, F(0), F(-14,100), F(-54,1000))
    slacks = {}
    for (i,j), p in lists.items():
        if (i,j) == (2,1):
            continue
        # For class 2 only omitted rows have to be protected. For every
        # other class the smallest retained difference protects ALL rows.
        index = 2 if i == 2 else 0
        gap = margin(p[index],j) - (b[j]-b[i])
        if (i,j) == (1,2):
            require(gap == 0 and p[0] == v, "Tie must go to class 1")
        else:
            require(gap > 0, "Competing class wins")
        slacks[f"{i}->{j}"] = str(gap)
    J = groups[2]
    outside = J-H
    T = {u for u in J if margin(u,1) <= threshold}
    require(len(J) == 119 and len(T) == 114 and J&H <= T, "Class 2 counts")
    require(errors(b) == T, "Sharp witness")
    require(len(outside) == 110 and len(T-H) == 105, "Unretained count")

    # If class 2 is hidden it ranks last and cannot outrank class 1.
    # If both scores are visible the threshold comparison is known.
    # Only rows whose hidden candidate is class 1 have a free comparison.
    hidden = {u: min(classes, key=lambda j: s[u][j]) for u in outside}
    free = {u for u in outside if hidden[u] == 1}
    require(len(free) == 28 and len(free & T) == 23, "Hidden class 1")
    fixed = outside-free
    require(all(hidden[u] != 2 or margin(u,1) <= 0 for u in fixed), "Hidden class 2")
    require(len(fixed) == 82 and fixed <= T, "Other conflicts")
    # Analytical completion certificates. For each free contrast the two
    # allowed values straddle the threshold, stay outside H, and keep rank.
    floor = margin(lists[2,1][2],1)
    step = F(1,2048)
    require(floor < threshold-step < threshold < threshold+step, "Prefix bound")
    clearance = min(threshold-max(margin(u,j) for j in classes if j!=1)
                    for u in free)
    require(clearance > step, "Class 1 may cease to be last")
    # The price is the number of forced losses minus the optimum error budget.
    lo = len(J&H)-2
    hi = len(J)-2
    lo4 = lo+len(fixed)
    require((lo,hi,lo4,hi-lo4) == (7,117,89,28), "Identified sets")
    return {
        "input_sha256": FROZEN,
        "condition": "Q-Amazon-s5",
        "rows": len(s),
        "minimum_errors": 2,
        "class_sizes": [len(groups[i]) for i in classes],
        "H2_per_class": [len(H & groups[i]) for i in classes],
        "H2_ids": sorted(H),
        "three_smallest_margin_ids": {f"{i}->{j}": p[:3] for (i,j),p in lists.items()},
        "threshold": str(threshold),
        "shared_witness": [str(x) for x in b],
        "witness_slacks_except_2_to_1": slacks,
        "retained_class_2_conflicts": sorted(T & H),
        "outside_class_2": len(outside),
        "outside_class_2_conflicts": len(T-H),
        "compatible_integer_prices_with_H2": [lo,hi],
        "extra_constraints": "Named top four original scores on each row",
        "known_outside_conflicts": len(fixed),
        "unseen_class_1_ids": sorted(free),
        "unseen_class_1_conflicts": sorted(free & T),
        "unseen_class_1_nonconflicts": sorted(free-T),
        "min_threshold_minus_gap_to_fourth": str(clearance),
        "two_sufficient_contrast_values": [str(threshold-step),str(threshold+step)],
        "compatible_integer_prices_with_H2_and_top4": [lo4,hi],
        "single_hidden_score_queries_for_exact_answer": len(free),
        "recorded_total_forced_losses": len(T),
        "recorded_constrained_agreements": len(ids)-len(T),
        "recorded_price": len(T)-2,
        "checks": "PASS",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, nargs="?",default=Path(__file__).resolve().parents[1]/TABLE, help="Replication.zip, or records.csv")
    args = parser.parse_args()
    print(json.dumps(certify(*read_frozen(args.archive)), indent=2))
