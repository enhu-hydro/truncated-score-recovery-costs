"""Two completions for a rank-truncated score archive.

The API assumes a consistent log and an error cap k (q in the article).
Class IDs are 0,...,C-1. Row IDs are distinct integers. Break score ties by
class ID and equal class-pair margins by row ID, lower ID first. Inputs are
exact rationals. This module does not solve the constrained problems.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from math import lcm


@dataclass
class Log:
    C: int
    k: int
    ranks: int
    reference: dict
    prefix: dict
    kept: dict
    visible: dict


def compress(scores, reference, k, ranks):
    """Record the k+1 smallest margins per pair AND the top ranks per row."""
    C = len(next(iter(scores.values())))
    if not (C >= 2 and k >= 0 and 0 <= ranks <= C and scores.keys()==reference.keys()):
        raise ValueError("Invalid dimensions, k, ranks or row IDs")
    J = range(C)
    s = {u: tuple(F(x) for x in row) for u,row in scores.items()}
    if any(len(s[u]) != C or reference[u] not in J for u in s):
        raise ValueError("Invalid row")
    groups = {i: [u for u in s if reference[u]==i] for i in J}
    prefix = {(i,j): tuple(sorted(groups[i],key=lambda u:(s[u][i]-s[u][j],u))[:k+1])
              for i in J for j in J if i!=j}
    keep = {u for p in prefix.values() for u in p}
    visible = {u: {j:s[u][j] for j in sorted(J,key=lambda j:(-s[u][j],j))[:ranks]}
               for u in s if u not in keep}
    return Log(C,k,ranks,dict(reference),prefix,{u:s[u] for u in keep},visible)


def endpoints(log):
    """Return (harder, easier) score tables from the summary alone.

    For each v, the first table maximizes L_v and the second minimizes it,
    provided the optimum error count is at most k. Test each constraint separately.
    """
    C = log.C
    J = range(C)
    if log.ranks == C or not log.visible:
        whole = dict(log.kept)
        whole.update({u:tuple(obs[j] for j in J) for u,obs in log.visible.items()})
        if compress(whole,log.reference,log.k,log.ranks) != log:
            raise ValueError("Inconsistent log")
        return dict(whole),dict(whole)
    values = [x for row in log.kept.values() for x in row]
    values.extend(x for row in log.visible.values() for x in row.values())
    denom = 1
    for x in values:
        denom = lcm(denom,F(x).denominator)
    eps = F(1,(4*C+1)*denom)
    M = 4*C*(1+max((abs(x) for x in values),default=0))
    hard,easy = dict(log.kept),dict(log.kept)
    for u,obs in log.visible.items():
        i = log.reference[u]
        floor = {}
        for j in J:
            if i == j:
                continue
            p = log.prefix[i,j]
            if len(p) != log.k+1:
                raise ValueError("Omitted row with an incomplete prefix")
            w = p[-1]
            floor[j] = log.kept[w][i]-log.kept[w][j]+(u<w)*eps
        if not obs:
            hard[u] = tuple(F(0) if j==i else -floor[j] for j in J)
            easy[u] = tuple(F(0) if j==i else -M for j in J)
            continue
        last = max(obs,key=lambda j:(-obs[j],j))
        cap = {j:obs[last]-(j<last)*eps for j in J if j not in obs}
        if i in obs:
            low = high = obs[i]
        else:
            low = max(obs[j]+floor[j] for j in obs)
            high = cap[i]
            if low > high:
                raise ValueError("Inconsistent interval for a hidden target")
        # For a hidden rival the worst case is the largest admissible score
        # at the smallest admissible reference. The best case has margin M.
        hard[u] = tuple(obs[j] if j in obs else low if j==i
                        else min(cap[j],low-floor[j]) for j in J)
        easy[u] = tuple(obs[j] if j in obs else high if j==i else high-M for j in J)
    for table in (hard,easy):
        if compress(table,log.reference,log.k,log.ranks) != log:
            raise ValueError("Inconsistent log or failed round trip")
    return hard,easy
