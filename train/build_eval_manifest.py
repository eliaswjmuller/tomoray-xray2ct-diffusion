"""Write labels.json (all splits) and eval_manifest.json (val + test: voxel hash, patient,
healthy) into a DRR folder.

  python train/build_eval_manifest.py --folder <drr_dir> --kind internal|rsna [--rsna_root DIR] [--internal_root DIR]
"""
import argparse
import hashlib
import json
import os
import pickle

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

PATHS = OmegaConf.load(os.path.join(os.path.dirname(__file__), "../config/paths.yaml")).paths


def image_hash(path):
    with open(path, "rb") as f:
        img = pickle.load(f)["image"]
    return hashlib.sha1(np.ascontiguousarray(img).tobytes()).hexdigest()[:16]


def internal_meta(names, internal_root):
    csv = pd.read_csv(os.path.join(internal_root, "internal_dedup.csv"), dtype=str).set_index("series_uid")
    out = {}
    for n in names:
        r = csv.loc[n[:-len(".pickle")]]
        out[n] = dict(patient=str(r.patient_id), healthy=r.healthy == "1", tags=r.tags.split("|"))
    return out


def rsna_meta(names, rsna_root):
    ct = pd.read_csv(os.path.join(rsna_root, "nifti", "clean_subset_with_tilt.csv"))
    lab = pd.read_csv(os.path.join(rsna_root, "rsna_metadata_labeled.csv"),
                      usecols=["series_uid", "lbl_any"])
    g = lab.groupby("series_uid").lbl_any.agg(n="size", nlab="count", anyp="max")
    ct = ct.merge(g, left_on="series_uid", right_index=True, how="left")
    ct["stem"] = ct.output_path.map(lambda p: os.path.basename(str(p)).replace(".nii.gz", ""))
    by = ct.set_index("stem")
    out = {}
    for n in names:
        r = by.loc[n[:-len(".pickle")]]
        # ICH-negative with every slice labelled
        healthy = bool(r.nlab == r.n and r.anyp == 0)
        out[n] = dict(patient=str(r.patient_id), healthy=healthy,
                      tags=["ICH-" if healthy else "ICH+/unlabelled"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", required=True)
    ap.add_argument("--kind", choices=["internal", "rsna"], required=True)
    ap.add_argument("--rsna_root", default=PATHS.rsna)
    ap.add_argument("--internal_root", default=PATHS.internal)
    a = ap.parse_args()

    with open(os.path.join(a.folder, "splits.json")) as f:
        sp = json.load(f)
    split_all = {n: s for s in ("train", "val", "test") for n in sp[s]}
    split_all = {n: s for n, s in split_all.items() if os.path.exists(os.path.join(a.folder, n))}
    meta = (internal_meta(list(split_all), a.internal_root) if a.kind == "internal"
            else rsna_meta(list(split_all), a.rsna_root))
    with open(os.path.join(a.folder, "labels.json"), "w") as f:
        json.dump({n: dict(split=s, **meta[n]) for n, s in split_all.items()}, f)
    for s in ("train", "val", "test"):
        ns = [n for n, t in split_all.items() if t == s]
        print(f"  labels {s}: {len(ns)} files, {sum(meta[n]['healthy'] for n in ns)} healthy")

    splits = ["val", "test"]
    split_of = {n: s for n, s in split_all.items() if s in splits}
    names = list(split_of)
    print(f"hashing {len(names)} pickles ({', '.join(splits)})")
    hashes = {n: image_hash(os.path.join(a.folder, n)) for n in names}
    entries = {n: dict(split=split_of[n], hash=hashes[n], **meta[n]) for n in names}

    uniq = {e["hash"]: e for e in entries.values()}
    for s in splits:
        u = [e for e in uniq.values() if e["split"] == s]
        print(f"  {s}: {sum(e['split'] == s for e in entries.values())} files, "
              f"{len(u)} unique, {sum(e['healthy'] for e in u)} healthy, "
              f"{len({e['patient'] for e in u})} patients")
    out = os.path.join(a.folder, "eval_manifest.json")
    with open(out, "w") as f:
        json.dump(dict(kind=a.kind, splits=splits, entries=entries), f, indent=1)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
