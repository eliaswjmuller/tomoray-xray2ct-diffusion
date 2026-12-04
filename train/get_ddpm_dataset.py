"""Brain DRR dataset for the conditional DDPM: pickles from data/generate_drr_brain.py,
one folder per cohort (each with its own splits.json), concatenated.
"""
import glob
import os
import json
import pickle

import hydra
import numpy as np
import torch
from torch.utils.data import Dataset, ConcatDataset


class BrainDRRDataset(Dataset):
    def __init__(self, folder, names, split):
        self.folder = folder
        self.source = os.path.basename(os.path.normpath(folder))
        self.paths = [os.path.join(folder, n) for n in names
                      if os.path.exists(os.path.join(folder, n))]
        if len(self.paths) < len(names):
            print(f"{folder} [{split}]: {len(names) - len(self.paths)}/{len(names)} pickles missing")

    def __len__(self):
        return len(self.paths)

    def healthy(self):
        """Per-sample healthy flag from labels.json (train/build_eval_manifest.py)."""
        with open(os.path.join(self.folder, "labels.json")) as f:
            lab = json.load(f)
        return [lab[os.path.basename(p)]["healthy"] for p in self.paths]

    def __getitem__(self, i):
        with open(self.paths[i], "rb") as f:
            d = pickle.load(f)
        img = torch.from_numpy(d["image"]).float()                        # (1, D, H, W) in [-1,1]
        proj = torch.from_numpy(d["projections"]).float().unsqueeze(1)    # (V, 1, Hd, Wd)
        ang = torch.from_numpy(d["angles"]).float()                       # (V,)
        return {"image": img, "projections": proj, "angles": ang, "name": d["name"]}


def get_hu_window(cfg):
    """HU window the pickles were rendered with (the same for every folder), for [-1,1] -> HU."""
    folder = hydra.utils.to_absolute_path(cfg.dataset.folders[0])
    with open(sorted(glob.glob(os.path.join(folder, "*.pickle")))[0], "rb") as f:
        w = pickle.load(f)["geometry"]["hu_window"]
    return float(w[0]), float(w[1])


def get_dataset(cfg):
    tr, va, te = [], [], []
    for fol in cfg.dataset.folders:
        fol = hydra.utils.to_absolute_path(fol)
        with open(os.path.join(fol, "splits.json")) as f:
            sp = json.load(f)
        tr.append(BrainDRRDataset(fol, sp["train"], "train"))
        va.append(BrainDRRDataset(fol, sp["val"], "val"))
        te.append(BrainDRRDataset(fol, sp["test"], "test"))
    return ConcatDataset(tr), ConcatDataset(va), ConcatDataset(te)


def indices_by_source(concat_ds):
    """{cohort: [indices]}, so an eval can draw cases from each cohort separately."""
    out, off = {}, 0
    for d in concat_ds.datasets:
        out.setdefault(d.source, []).extend(range(off, off + len(d)))
        off += len(d)
    return out


def eval_cases(cfg, splits=("val",), healthy_only=True):
    """Evaluation pool from eval_manifest.json: one entry per unique scan, optionally healthy only."""
    sets = dict(zip(("train", "val", "test"), get_dataset(cfg)))
    out, seen = [], set()
    for sp in splits:
        for d in sets[sp].datasets:
            with open(os.path.join(d.folder, "eval_manifest.json")) as f:
                man = json.load(f)["entries"]
            for i, p in enumerate(d.paths):
                e = man[os.path.basename(p)]
                if e["hash"] in seen or (healthy_only and not e["healthy"]):
                    continue
                seen.add(e["hash"])
                out.append(dict(ds=d, i=i, src=d.source, name=os.path.basename(p),
                                patient=e["patient"], healthy=e["healthy"], split=sp))
    return out


def pick_cases(pool, n_cases, seed=0):
    """[(case, donor)]: n_cases per cohort (<=0 -> all); donor = other patient, same cohort."""
    rng = np.random.default_rng(seed)
    by_src = {}
    for c in pool:
        by_src.setdefault(c["src"], []).append(c)
    out = []
    for src, cs in by_src.items():
        if len({c["patient"] for c in cs}) < 2:
            print(f"skip {src}: fewer than 2 patients in pool"); continue
        k = len(cs) if n_cases <= 0 else min(n_cases, len(cs))
        for t in np.linspace(0, len(cs) - 1, k).astype(int):
            donors = [o for o in cs if o["patient"] != cs[t]["patient"]]
            out.append((cs[t], donors[rng.integers(len(donors))]))
    return out


def sample_weights(concat_ds, cfg):
    """WeightedRandomSampler weights: sample_shares per cohort, pathology_fraction within one."""
    shares = {str(k): float(v) for k, v in cfg.dataset.sample_shares.items()}
    patho = {str(k): float(v) for k, v in cfg.dataset.pathology_fraction.items()}
    sizes = {d.source: len(d) for d in concat_ds.datasets}
    named = sum(shares.values())
    rest = [k for k in sizes if k not in shares]      # unnamed cohorts share the rest by size
    rest_n = sum(sizes[k] for k in rest)
    for k in rest:
        shares[k] = (1.0 - named) * sizes[k] / rest_n

    w = []
    for d in concat_ds.datasets:
        src = d.source
        n = len(d)
        if src in patho:
            h = d.healthy()
            nh, npat = sum(h), n - sum(h)
            p = patho[src]
            w.extend([shares[src] * ((1 - p) / nh if x else p / npat) for x in h])
            print(f"  {src}: {shares[src]:.1%} of draws, {p:.0%} of them pathological")
        else:
            w.extend([shares[src] / n] * n)
            print(f"  {src}: {shares[src]:.1%} of draws")
    return torch.as_tensor(w, dtype=torch.double)
