"""Independent fixed-point check, using NumPy and the frozen NPZ (not CSV)."""
import hashlib
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def check(ok):
    if not ok:
        raise ValueError("NPZ certificate mismatch")


def run(path):
    nested = "01_Review/Replication.zip"
    entry = "results/v18/blind_node_scores/qwen15__amazon_ratings__s5.npz"
    if path.is_dir():
        buf = (path/entry).read_bytes()
    else:
        with ZipFile(path) as bundle:
            if nested in bundle.namelist():
                with ZipFile(io.BytesIO(bundle.read(nested))) as pack:
                    buf = pack.read(entry)
            else:
                buf = bundle.read(entry)
    check(hashlib.sha256(buf).hexdigest() ==
          "7625488536853c0b782ad386fedbb2adb4bbe5281397de6dcd33fedf983f407e")
    unit = 2**26
    with np.load(io.BytesIO(buf), allow_pickle=False) as f:
        z = f["scores__cal_16__direct_hard_anchor"].astype(np.float64)
        target = np.argmax(f["scores__raw_probe"], axis=1)
        nodes = f["test_node_ids"]
    Z = (z * unit).astype(np.int64)
    check(np.array_equal(Z/unit, z) and Z.shape == (512, 5))
    check(abs(Z).max() < 100*unit)
    order = (-Z).argsort(axis=1)
    check(np.all(np.diff(np.sort(Z,axis=1), axis=1)>0))
    third = np.zeros((5,5),dtype=np.int64)
    core = np.zeros(512,dtype=bool)
    for i in range(5):
        a = Z[target == i]
        # Vectorized order statistics. Ignore the comparison to oneself.
        values = a[:,i,None]-a
        third[i] = np.partition(values, 2, axis=0)[2]
        keep = values <= third[i]
        keep[:,i] = False
        check(np.all(keep.sum(axis=0)[np.arange(5)!=i] == 3))
        core[target==i] = keep.any(axis=1)

    idx = np.where(nodes == 431)[0].item()
    d = Z[idx,2]-Z[idx,1]
    check(target[idx] == 1 and core[idx] and d == 5957074)
    # Certify one offset for every allowed completion. The factor 1000
    # keeps the decimal entries and the critical margin exact.
    B = np.array([-100*unit,1000*d,0,-140*unit,-54*unit],dtype=np.int64)
    A = Z*1000 + B
    chosen = np.argmax(A, axis=1)
    two = target==2
    conflicts = two & (Z[:,2]-Z[:,1] <= d)
    check(np.array_equal(conflicts,chosen!=target))
    check(np.all(conflicts[core & two]))
    for i in (0,1,3,4):
        lower = (third[i]*1000 + B[i]-B)
        check(np.all(lower[np.arange(5)!=i]>0))
    check(np.all((third[2]*1000+B[2]-B)[[0,3,4]]>0))
    for off in ([-119,-46,0,-164,-76],[-120,-67,0,-173,-85]):
        picked = (Z*1000 + unit*np.array(off)).argmax(axis=1)
        check((picked!=target).sum()==2 and (picked[core]!=target[core]).sum()==2)
    unseen = two & ~core
    free = unseen & (order[:,-1]==1)
    check(np.all(conflicts[unseen & ~free]))
    fourth_score = Z[np.arange(len(nodes)),order[:,3]]
    check(third[2,1]<d-unit//2048)
    check(np.all((Z[:,2]-fourth_score)[free] < d-unit//2048))
    check((core.sum(),unseen.sum(),free.sum(),conflicts[free].sum())==(38,110,28,23))
    # Agreement with the independent standard-library certificate.
    cert = json.loads(Path(__file__).with_name("verified").joinpath("certificate.json").read_text("utf8"))
    check(cert["H2_ids"] == sorted(nodes[core].tolist()))
    check(cert["unseen_class_1_ids"] == sorted(nodes[free].tolist()))
    check(cert["unseen_class_1_nonconflicts"] == sorted(nodes[free & ~conflicts].tolist()))
    check(cert["recorded_price"] == conflicts.sum()-2 == 112)
    check(cert["compatible_integer_prices_with_H2"] ==
          [(core & two).sum()-2, two.sum()-2])
    check(cert["compatible_integer_prices_with_H2_and_top4"] ==
          [(two & ~free).sum()-2, two.sum()-2])
    print("NPZ PASS. 38 retained, 110 outside target 2, 28 hidden comparisons, 23 conflicts.")
    print("Integer price ranges: 7..117, 89..117. Full log: 112.")


if __name__ == "__main__":
    run(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1])
