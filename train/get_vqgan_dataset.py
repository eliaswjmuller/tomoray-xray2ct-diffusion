import os
import json
import glob
import random
from collections import defaultdict

import pandas as pd
import torch
from torch.utils.data import ConcatDataset, WeightedRandomSampler

from data.verse_nifti import VerseDataset


def _uid(rel):
    return os.path.basename(rel)[:-len(".nii.gz")]


def resolve_splits(root_dir, subset_csv, by_patient=False, seed=1):
    """Cached 80/10/10 {train,val,test} of the root-relative nifti paths listed in subset_csv."""
    df = pd.read_csv(os.path.join(root_dir, subset_csv), dtype=str)
    tag = os.path.splitext(os.path.basename(subset_csv))[0]
    if by_patient:
        tag += "_bypatient"   # never reuse a series-level split
    json_path = os.path.join(root_dir, f"splits_{tag}.json")

    if os.path.exists(json_path):
        print(f"Loading existing splits : {json_path}")
        with open(json_path) as f:
            return json.load(f)

    keep = set(df["series_uid"])
    files = sorted(glob.glob(os.path.join(root_dir, "**", "*.nii.gz"), recursive=True))
    files = [os.path.relpath(p, root_dir) for p in files]
    files = [r for r in files if _uid(r) in keep]

    # split the patients, so no patient straddles splits (or the series)
    if by_patient:
        patient = dict(zip(df["series_uid"], df["patient_id"]))
    groups = defaultdict(list)
    for r in files:
        groups[patient[_uid(r)] if by_patient else r].append(r)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    n_tr, n_va = int(len(keys) * 0.80), int(len(keys) * 0.10)
    parts = {"train": keys[:n_tr], "val": keys[n_tr:n_tr + n_va], "test": keys[n_tr + n_va:]}
    splits = {k: [f for key in ks for f in groups[key]] for k, ks in parts.items()}

    # tmp + rename: parallel DRR shards read this file
    tmp_path = f"{json_path}.{os.getpid()}.tmp"
    with open(tmp_path, "w") as f:
        json.dump(splits, f, indent=4)
    os.replace(tmp_path, json_path)
    print(f"Split saved: {json_path} | files train={len(splits['train'])} "
          f"val={len(splits['val'])} test={len(splits['test'])}")
    return splits


def get_dataset(cfg):
    """(train, val) datasets; the replay cohort joins the train split only."""
    d, seed = cfg.dataset, cfg.model.seed

    def make(root, names, split):
        return VerseDataset(root, split=split, spatial_size=tuple(d.spatial_size), data_list=names,
                            hu_min=float(d.hu_min), hu_max=float(d.hu_max))

    splits = resolve_splits(d.root_dir, d.subset_csv, True, seed)
    train = make(d.root_dir, splits["train"], "train")
    if "replay" in d:
        rsp = resolve_splits(d.replay.root_dir, d.replay.subset_csv, True, seed)
        train = ConcatDataset([train, make(d.replay.root_dir, rsp["train"], "train")])
    return train, make(d.root_dir, splits["val"], "val")


def train_sampler(train, cfg):
    """Replay cohort gets replay.share of replay.epoch_samples draws; None without replay."""
    if "replay" not in cfg.dataset:
        return None
    rp = cfg.dataset.replay
    own, rep = (len(d) for d in train.datasets)
    w = torch.cat([torch.full((own,), (1 - rp.share) / own), torch.full((rep,), rp.share / rep)])
    return WeightedRandomSampler(w.double(), num_samples=rp.epoch_samples, replacement=True)
