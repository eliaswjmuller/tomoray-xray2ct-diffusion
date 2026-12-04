"""Write eval_manifest.json into a DRR folder: per pickle, a voxel hash, patient id and
healthy flag. get_ddpm_dataset.eval_cases() reads it to build a deduplicated,
healthy-only evaluation pool with real wrong-patient donors.

Why: the internal folder stores byte-identical copies of one scan under several case
tags (NORM/HEM/SDH/USZ), so per-file evaluation double-counts and idx+1 donors can be
the same scan.

Also writes labels.json (patient, healthy) for every split, train included: what
get_ddpm_dataset.sample_weights uses to cap the pathology share of training draws.
Internal labels come from internal_dedup.csv (train/make_internal_split.py), which keeps
one untagged file per scan -- its own filename no longer carries the NORM tag.

  python train/build_eval_manifest.py --folder <drr_dir> --kind internal
  python train/build_eval_manifest.py --folder <drr_dir> --kind rsna --rsna_root <dir>
"""
import argparse
import hashlib
import json
import os
import pickle

import numpy as np

def image_hash(path):
    with open(path, "rb") as f:
        img = pickle.load(f)["image"]
    return hashlib.sha1(np.ascontiguousarray(img).tobytes()).hexdigest()[:16]


def internal_meta(names, internal_root):
    # healthy = every copy of the scan is untagged or NORM, and at least one is NORM;
    # make_internal_split.py resolved that over the copies and wrote it to the csv
    import pandas as pd
    csv = pd.read_csv(os.path.join(internal_root, "internal_dedup.csv"), dtype=str).set_index("series_uid")
    out = {}
    for n in names:
        s = n[:-len(".pickle")] if n.endswith(".pickle") else n
        if s not in csv.index:                    # duplicate copy or CT-BRAIN: not in the split
            out[n] = dict(patient=s, healthy=False, tags=["excluded"])
            continue
        r = csv.loc[s]
        out[n] = dict(patient=str(r.patient_id), healthy=r.healthy == "1", tags=r.tags.split("|"))
    return out


def rsna_meta(names, rsna_root):
    import pandas as pd
    ct = pd.read_csv(os.path.join(rsna_root, "nifti", "clean_subset_with_tilt.csv"))
    lab_path = os.path.join(rsna_root, "rsna_metadata_labeled.csv")
    cols = pd.read_csv(lab_path, nrows=0).columns
    sk = "series_uid" if "series_uid" in cols else "SeriesInstanceUID"
    lab = pd.read_csv(lab_path, usecols=[sk, "lbl_any"])
    g = lab.groupby(sk).lbl_any.agg(n="size", nlab="count", anyp="max")
    ct = ct.merge(g, left_on="series_uid", right_index=True, how="left")
    stem = lambda p: os.path.basename(str(p)).replace(".nii.gz", "").replace(".pickle", "")
    ct["stem"] = ct.output_path.map(stem)
    by = ct.set_index("stem")
    out = {}
    for n in names:
        s = stem(n)
        if s not in by.index:
            out[n] = dict(patient=s, healthy=False, tags=["unmatched"])
            continue
        r = by.loc[s]
        # ICH-negative with every slice labelled; RSNA labels haemorrhage only
        healthy = bool(r.nlab == r.n and r.anyp == 0)
        out[n] = dict(patient=str(r.patient_id), healthy=healthy,
                      tags=["ICH-" if healthy else "ICH+/unlabelled"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", required=True)
    ap.add_argument("--kind", choices=["internal", "rsna"], required=True)
    ap.add_argument("--rsna_root", default=os.path.expanduser(
        "~/Desktop/tomoray/datasets/Brain_RSNA_2019/brain_rsna_2019"))
    ap.add_argument("--internal_root", default=os.path.expanduser(
        "~/Desktop/tomoray/datasets/brain_dataset/CTs"))
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    a = ap.parse_args()

    with open(os.path.join(a.folder, "splits.json")) as f:
        sp = json.load(f)
    split_all = {os.path.basename(n): s for s in ("train", "val", "test") for n in sp.get(s, [])}
    split_all = {n: s for n, s in split_all.items() if os.path.exists(os.path.join(a.folder, n))}
    meta = (internal_meta(list(split_all), a.internal_root) if a.kind == "internal"
            else rsna_meta(list(split_all), a.rsna_root))
    with open(os.path.join(a.folder, "labels.json"), "w") as f:
        json.dump({n: dict(split=s, **meta[n]) for n, s in split_all.items()}, f)
    for s in ("train", "val", "test"):
        ns = [n for n, t in split_all.items() if t == s]
        print(f"  labels {s}: {len(ns)} files, {sum(meta[n]['healthy'] for n in ns)} healthy")

    split_of = {n: s for n, s in split_all.items() if s in a.splits}
    names = list(split_of)
    print(f"hashing {len(names)} pickles ({', '.join(a.splits)})")
    hashes = {n: image_hash(os.path.join(a.folder, n)) for n in names}
    entries = {n: dict(split=split_of[n], hash=hashes[n], **meta[n]) for n in names}

    uniq = {e["hash"]: e for e in entries.values()}
    for s in a.splits:
        u = [e for e in uniq.values() if e["split"] == s]
        print(f"  {s}: {sum(e['split'] == s for e in entries.values())} files, "
              f"{len(u)} unique, {sum(e['healthy'] for e in u)} healthy, "
              f"{len({e['patient'] for e in u})} patients")
    out = os.path.join(a.folder, "eval_manifest.json")
    with open(out, "w") as f:
        json.dump(dict(kind=a.kind, splits=a.splits, entries=entries), f, indent=1)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
