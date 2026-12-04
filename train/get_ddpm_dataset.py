"""Brain DRR dataset for the conditional DDPM.

Loads the pickles written by data/generate_drr_brain.py (each already holds the
canonical VQGAN-preprocessed image, so NO re-preprocessing here) and returns
{image:[1,D,H,W], projections:[V,1,Hd,Wd], angles:[V]}. Multiple source folders
(RSNA + internal), each with its own patient-safe splits.json, are concatenated.
"""
import os
import json
import pickle

import hydra
import numpy as np
import torch
from torch.utils.data import Dataset, ConcatDataset

# what everything rendered before the window became configurable used
DEFAULT_HU_WINDOW = (-300.0, 1000.0)


def folder_hu_window(folder):
    """Intensity window a folder of pickles was rendered with, for [-1,1] -> HU.

    Older pickles predate the field; they were all rendered at the default.
    """
    import glob as _glob
    hit = sorted(_glob.glob(os.path.join(folder, "*.pickle")))
    if not hit:
        return DEFAULT_HU_WINDOW
    with open(hit[0], "rb") as f:
        d = pickle.load(f)
    w = d.get("geometry", {}).get("hu_window")
    return (float(w[0]), float(w[1])) if w else DEFAULT_HU_WINDOW


class BrainDRRDataset(Dataset):
    def __init__(self, folder, names, split=""):
        self.folder = folder
        self.source = os.path.basename(os.path.normpath(folder))
        self.paths = [os.path.join(folder, n) for n in names
                      if os.path.exists(os.path.join(folder, n))]
        n_missing = len(names) - len(self.paths)
        if n_missing:
            # a dead render shard would otherwise silently shrink the dataset
            print(f"WARNING: {folder} [{split}]: {n_missing}/{len(names)} pickles "
                  f"missing, DRR generation is incomplete.")

    def __len__(self):
        return len(self.paths)

    def healthy(self):
        """Per-sample healthy flag from labels.json (train/build_eval_manifest.py)."""
        path = os.path.join(self.folder, "labels.json")
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} missing: run train/build_eval_manifest.py")
        with open(path) as f:
            lab = json.load(f)
        return [lab[os.path.basename(p)]["healthy"] for p in self.paths]

    def stored(self, i, key):
        """Extra pickle field kept out of the training batch (spine: 'mask' = vertebra
        labels (D,H,W), 'geometry', 'proj_raw_range'); None when the pickle lacks it."""
        with open(self.paths[i], "rb") as f:
            return pickle.load(f).get(key)

    def __getitem__(self, i):
        with open(self.paths[i], "rb") as f:
            d = pickle.load(f)
        img = torch.from_numpy(d["image"]).float()          # (1, D, H, W) in [-1,1]
        proj = torch.from_numpy(d["projections"]).float()   # (V, Hd, Wd)
        if proj.ndim == 3:
            proj = proj.unsqueeze(1)                         # (V, 1, Hd, Wd)
        ang = torch.from_numpy(d["angles"]).float()          # (V,)
        return {"image": img, "projections": proj, "angles": ang, "name": d.get("name", "")}


def get_hu_window(cfg):
    """Window shared by every source folder. Mixing windows in one ConcatDataset would
    put two different HU->[-1,1] mappings in the same batch, so it is refused."""
    folders = list(cfg.dataset.folders) if "folders" in cfg.dataset else [cfg.dataset.folder]
    wins = {folder_hu_window(hydra.utils.to_absolute_path(f)): f for f in folders}
    if len(wins) > 1:
        raise ValueError(
            "source folders were rendered with different intensity windows: "
            + ", ".join(f"{f} -> {w}" for w, f in wins.items())
            + ". Re-render so they match.")
    win = next(iter(wins))
    want = (cfg.dataset.get("hu_min"), cfg.dataset.get("hu_max"))
    if None not in want and tuple(map(float, want)) != win:
        raise ValueError(f"pickles were rendered at {win} HU but cfg.dataset expects "
                         f"{tuple(map(float, want))}; repoint folders or re-render.")
    return win


def get_dataset(cfg):
    folders = list(cfg.dataset.folders) if "folders" in cfg.dataset else [cfg.dataset.folder]
    get_hu_window(cfg)          # fail fast on a mixed-window concat
    tr, va, te = [], [], []
    for fol in folders:
        fol = hydra.utils.to_absolute_path(fol)
        with open(os.path.join(fol, "splits.json")) as f:
            sp = json.load(f)
        tr.append(BrainDRRDataset(fol, sp.get("train", []), "train"))
        va.append(BrainDRRDataset(fol, sp.get("val", []), "val"))
        te.append(BrainDRRDataset(fol, sp.get("test", []), "test"))
    return ConcatDataset(tr), ConcatDataset(va), ConcatDataset(te)


def source_labels(concat_ds):
    """Cohort name per sample index of a ConcatDataset, for per-cohort reporting."""
    out = []
    for d in concat_ds.datasets:
        out.extend([getattr(d, "source", "?")] * len(d))
    return out


def indices_by_source(concat_ds):
    """{cohort: [indices]} -- lets an eval draw cases from each cohort separately.

    Sampling uniformly over the concatenation instead would hand almost every case to
    the largest cohort (RSNA is ~98% of val), so the smaller one would go unmeasured.
    """
    out, off = {}, 0
    for d in concat_ds.datasets:
        out.setdefault(getattr(d, "source", "?"), []).extend(range(off, off + len(d)))
        off += len(d)
    return out


MANIFEST = "eval_manifest.json"


def eval_cases(cfg, splits=("val",), healthy_only=True):
    """Evaluation pool: one entry per unique scan, optionally healthy only.

    Internal folders hold byte-identical copies of a scan under different case tags,
    so indexing a split directly double-counts and can pick a copy as the
    wrong-patient donor. Needs eval_manifest.json (train/build_eval_manifest.py).
    """
    sets = dict(zip(("train", "val", "test"), get_dataset(cfg)))
    out, seen = [], set()
    for sp in splits:
        for d in sets[sp].datasets:
            if not d.paths:
                continue
            mpath = os.path.join(d.folder, MANIFEST)
            if not os.path.exists(mpath):
                raise FileNotFoundError(f"{mpath} missing: run train/build_eval_manifest.py")
            with open(mpath) as f:
                man = json.load(f)["entries"]
            for i, p in enumerate(d.paths):
                e = man.get(os.path.basename(p))
                if e is None:
                    raise KeyError(f"{p} not in {mpath}: manifest is stale, rebuild it")
                if e["hash"] in seen or (healthy_only and not e["healthy"]):
                    continue
                seen.add(e["hash"])
                out.append(dict(ds=d, i=i, src=d.source, name=os.path.basename(p),
                                patient=e["patient"], healthy=e["healthy"], split=sp))
    return out


def pick_cases(pool, n_cases, seed=0):
    """[(case, donor)] from an eval_cases pool: n_cases spread over each cohort
    (<=0 -> all). The donor is a different PATIENT from the same cohort, so the swap
    control isolates "wrong patient", not "wrong scanner" or "same scan, other tag".
    """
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
    """Per-sample weights for a WeightedRandomSampler, or None if unconfigured.

    cfg.dataset.sample_shares maps a cohort name to the share of drawn samples it
    should receive. Cohorts left out split the remainder in proportion to their size,
    which reproduces uniform sampling when nothing is configured.

    Uniform sampling over a 13738/436 concatenation gives the small cohort 3.1% of the
    gradient signal; if that cohort is the target domain, this is how you change it.

    cfg.dataset.pathology_fraction maps a cohort to the share of ITS draws that are
    pathological (labels.json); the cohort's overall share is unchanged.
    """
    shares = cfg.dataset.get("sample_shares", None) or {}
    patho = {str(k): float(v) for k, v in dict(cfg.dataset.get("pathology_fraction", None) or {}).items()}
    if not shares and not patho:
        return None
    shares = {str(k): float(v) for k, v in dict(shares).items()}
    sizes = {getattr(d, "source", "?"): len(d) for d in concat_ds.datasets}
    unknown = (set(shares) | set(patho)) - set(sizes)
    if unknown:
        raise ValueError(f"sample_shares/pathology_fraction name unknown cohorts {sorted(unknown)}; "
                         f"available: {sorted(sizes)}")
    named = sum(shares.values())
    if named > 1.0 + 1e-9:
        raise ValueError(f"sample_shares sum to {named:.3f} > 1")
    rest = [k for k in sizes if k not in shares]
    rest_n = sum(sizes[k] for k in rest)
    for k in rest:
        shares[k] = (1.0 - named) * sizes[k] / rest_n if rest_n else 0.0

    w, drawn_patho, labelled = [], 0.0, 0.0
    for d in concat_ds.datasets:
        src = getattr(d, "source", "?")
        n = len(d)
        if src in patho and n:
            h = d.healthy()
            nh, npat = sum(h), n - sum(h)
            if not nh or not npat:
                raise ValueError(f"{src}: pathology_fraction needs both healthy and pathological samples")
            p = patho[src]
            w.extend([shares[src] * ((1 - p) / nh if x else p / npat) for x in h])
        else:
            w.extend([shares[src] / n if n else 0.0] * n)
        if n and os.path.exists(os.path.join(d.folder, "labels.json")):
            h = d.healthy()
            drawn_patho += sum(wi for wi, x in zip(w[-n:], h) if not x)
            labelled += shares[src]
            print(f"  {src}: {shares[src]:.1%} of draws, pathological {100 * (n - sum(h)) / n:.0f}% of files "
                  f"-> {100 * sum(wi for wi, x in zip(w[-n:], h) if not x) / shares[src]:.0f}% of its draws")
    if labelled:
        print(f"  pathological share of draws over labelled cohorts ({labelled:.0%} of draws): "
              f"{drawn_patho / labelled:.1%}")
    return torch.as_tensor(w, dtype=torch.double)
