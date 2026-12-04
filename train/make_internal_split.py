"""Deduplicated, patient-wise internal split with a healthy test set.

The internal folder stores byte-identical copies of one scan under several case tags
(NORM/HEM/SDH/USZ), and 120 files are the public CT-BRAIN set. This keeps one file per
unique scan (voxel hash), drops CT-BRAIN, and splits by patient: N_TEST healthy scans
for test, N_VAL for val, everything else (pathology + remaining healthy) for train.
Healthy = every copy is NORM or untagged, and at least one is NORM.

Writes, next to the NIfTIs, what resolve_splits() loads for subset_csv=internal_dedup.csv:
  internal_dedup.csv                      series_uid, patient_id, healthy, tags
  splits_internal_dedup_bypatient.json    {train, val, test}

  python train/make_internal_split.py [--root DIR] [--n-test 30] [--n-val 10] [--seed 1]
"""
import argparse
import csv
import hashlib
import json
import os
import re
import sys
from collections import defaultdict
from multiprocessing import Pool

import nibabel as nib
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from train.get_vqgan_dataset import _uid

TAG = re.compile(r"_\d+_(NORM|HEM|SDH|USZ|NATIV)_")


def voxel_hash(path):
    img = nib.load(path)
    return hashlib.sha1(np.ascontiguousarray(np.asarray(img.dataobj)).tobytes()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/home/user/Desktop/tomoray/datasets/brain_dataset/CTs")
    ap.add_argument("--n-test", type=int, default=30)
    ap.add_argument("--n-val", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    files = sorted(f for f in os.listdir(a.root) if f.endswith(".nii.gz") and not f.startswith("CT-BRAIN"))
    with Pool(16) as p:
        hashes = dict(zip(files, p.map(voxel_hash, [os.path.join(a.root, f) for f in files])))

    copies = defaultdict(list)
    for f in files:
        copies[hashes[f]].append(f)
    scans = []
    for h, fs in copies.items():
        tags = {m.group(1) if (m := TAG.search(f)) else "base" for f in fs}
        keep = min(fs, key=lambda f: (TAG.search(f) is not None, f))   # prefer the untagged copy
        patients = {f.split("_")[0] for f in fs}
        assert len(patients) == 1, f"one scan, several patient ids: {fs}"
        scans.append(dict(file=keep, patient=patients.pop(), tags=sorted(tags),
                          healthy="NORM" in tags and tags <= {"NORM", "base"}))

    # a patient counts as healthy only if all their scans are; whole patients move together
    by_pat = defaultdict(list)
    for s in scans:
        by_pat[s["patient"]].append(s)
    healthy_pats = sorted(p for p, ss in by_pat.items() if all(s["healthy"] for s in ss))
    rng = np.random.default_rng(a.seed)
    rng.shuffle(healthy_pats)
    split_of, n = {}, {"test": 0, "val": 0}
    for p in healthy_pats:
        for k, cap in (("test", a.n_test), ("val", a.n_val)):
            if n[k] < cap:
                split_of[p] = k
                n[k] += len(by_pat[p])
                break
    splits = {"train": [], "val": [], "test": []}
    for p, ss in sorted(by_pat.items()):
        splits[split_of.get(p, "train")] += [s["file"] for s in ss]

    # csv module: filenames contain commas ("nativ_0,80_Hr40")
    with open(os.path.join(a.root, "internal_dedup.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["series_uid", "patient_id", "healthy", "tags"])
        for s in sorted(scans, key=lambda s: s["file"]):
            w.writerow([_uid(s["file"]), s["patient"], int(s["healthy"]), "|".join(s["tags"])])
    with open(os.path.join(a.root, "splits_internal_dedup_bypatient.json"), "w") as f:
        json.dump(splits, f, indent=4)

    print(f"{len(files)} internal files -> {len(scans)} unique scans, {len(by_pat)} patients, "
          f"{sum(s['healthy'] for s in scans)} healthy")
    healthy = {s["file"] for s in scans if s["healthy"]}
    for k, v in splits.items():
        print(f"  {k:5s}: {len(v):3d} scans, {sum(f in healthy for f in v):3d} healthy, "
              f"{len({f.split('_')[0] for f in v}):3d} patients")


if __name__ == "__main__":
    main()
