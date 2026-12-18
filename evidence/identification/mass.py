"""Check the prefix-free token probability certificate from the top-four log.

The five token strings below are class_token_seqs, record 6 of
results/v18/blind_confirm_qwen15.jsonl. No full score table is needed.
The optional --check-source flag compares this metadata with its source.
"""
from fractions import Fraction as F
from pathlib import Path
import argparse
import json

ROOT = Path(__file__).resolve().parent
TOKENS = (
    (220, 18, 13, 20, 62, 61028),
    (220, 19, 13, 15, 62, 61028),
    (220, 19, 13, 20, 62, 61028),
    (220, 20, 13, 15, 62, 61028, 62, 19781),
    (220, 20, 13, 15, 62, 61028, 94819),
)


def verify_tokens(strings):
    if not strings or any(not x for x in strings):
        raise ValueError("Empty token list")
    for i, x in enumerate(strings):
        for j, y in enumerate(strings):
            if i != j and tuple(x) == tuple(y[:len(x)]):
                raise ValueError("A candidate is a prefix of another")
    return tuple(map(len, strings))


def compare_source():
    log = ROOT.parent/"results/v18/blind_confirm_qwen15.jsonl"
    r = json.loads(log.read_bytes().splitlines()[5])
    if ((r["dataset"], r["split_id"]) != ("amazon_ratings", 5)
            or tuple(map(tuple, r["class_token_seqs"])) != TOKENS
            or tuple(r["class_token_lengths"]) != verify_tokens(TOKENS)):
        raise ValueError("Token metadata mismatch")


def mass_bound(scores, lengths):
    # If x >= 0, exp(-x) <= 1 / (1 + x + x*x/2). No floating-point exp.
    mass = F(0)
    for s, length in zip(scores, lengths, strict=True):
        x = -length * F(s)
        if x < 0:
            raise ValueError("Invalid score cap")
        mass += 1 / (1 + x + x*x/2)
    return mass


def certify(path):
    lens = verify_tokens(TOKENS)
    log = json.loads(path.read_bytes())
    if log["classes"] != 5 or log["ranks"] != 4:
        raise ValueError("Expected five classes and four visible entries")
    rows = {u:tuple(map(F, v)) for u,v in log["kept"]}
    retained = set(rows)
    for u, pairs in log["visible"]:
        obs = {i:F(s) for i,s in pairs}
        if (u in rows or len(pairs) != 4 or len(obs) != 4
                or not set(obs) <= set(range(5))):
            raise ValueError("Invalid top-four row")
        cap = min(obs.values())
        rows[u] = tuple(obs.get(j,cap) for j in range(5))
    if (len(retained) != len(log["kept"]) or len(retained) != 38
            or len(rows) != 512 or set(rows) != {u for u,_ in log["ref"]}):
        raise ValueError("Invalid row IDs")
    bounds = {u:mass_bound(scores, lens) for u,scores in rows.items()}
    peak, node = max((b,u) for u,b in bounds.items())
    if peak >= F(4,5):
        raise ValueError("The stated sufficient bound failed")
    return len(rows),len(retained),node,peak


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-source", action="store_true")
    args = parser.parse_args()
    if args.check_source:
        compare_source()
        print("Token strings and lengths agree with the archived metadata.")
    n,h,u,val = certify(ROOT/"observed/top4.json")
    print("Prefix-free lengths", verify_tokens(TOKENS))
    print(f"{n} rational upper bounds, including {h} complete rows.")
    print(f"Maximum at {u}: {val} (approximately {float(val):.9f}), below 4/5.")
