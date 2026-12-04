"""RSNA 2019 step 1: index DICOM headers (.dcm / .dcm.gz) into a per-slice CSV, resumable.

  python data/rsna_2019/rsna_indexing.py --dcm_dir <stage_2_train> --output_csv <csv> [--labels_csv auto|none|<csv>]
"""

import argparse
import gzip
import os
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
from tqdm import tqdm


# RSNA UIDs violate the DICOM UI VR
warnings.filterwarnings(
    "ignore",
    message="Invalid value for VR UI",
    category=UserWarning,
    module="pydicom.valuerep",
)

HEMORRHAGE_SUBTYPES = (
    "epidural",
    "intraparenchymal",
    "intraventricular",
    "subarachnoid",
    "subdural",
    "any"
)

COLUMNS = [
    # identity
    "filename", "sop_uid", "study_uid", "series_uid", "patient_id",
    "instance_number", "study_date", "acquisition_date",
    # geometry
    "image_pos_x", "image_pos_y", "image_pos_z", "slice_location",
    "iop_0", "iop_1", "iop_2", "iop_3", "iop_4", "iop_5",
    "gantry_tilt_deg", "patient_position",
    "pixel_spacing_x", "pixel_spacing_y", "slice_thickness",
    "rows", "columns",
    # pixel
    "rescale_slope", "rescale_intercept", "photometric_interpretation",
    "bits_stored", "pixel_representation",
    "window_center", "window_width",
    # scan
    "manufacturer", "manufacturer_model_name", "kvp",
    "xray_tube_current", "exposure", "convolution_kernel",
    "body_part_examined",
    # NaN on success, error string on failure
    "error",
]


def _g(ds, name, cast=None, idx=None):
    """DICOM tag value, or None when missing / empty / not castable."""
    if name not in ds:
        return None
    val = ds.data_element(name).value
    if val is None or val == "":
        return None
    if idx is not None:
        try:
            val = val[idx]
        except (TypeError, IndexError):
            return None
    if cast is not None:
        try:
            val = cast(val)
        except (TypeError, ValueError):
            return None
    return val


def _first(val, cast=None):
    """First element of a multi-value tag (or the value itself), optionally cast."""
    if val is None:
        return None
    if hasattr(val, "__iter__") and not isinstance(val, (str, bytes)):
        try:
            v = val[0]
        except (TypeError, IndexError):
            return None
    else:
        v = val
    if cast is not None:
        try:
            return cast(v)
        except (TypeError, ValueError):
            return None
    return v


def gantry_tilt_deg_from_iop(iop):
    """Angle between the slice normal and +Z, in degrees."""
    if iop is None or len(iop) != 6:
        return None
    normal = np.cross(np.array(iop[:3]), np.array(iop[3:]))
    n_norm = np.linalg.norm(normal)
    if n_norm < 1e-9:
        return None
    normal = normal / n_norm
    cos_z = float(np.clip(abs(normal[2]), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_z)))


def _row_from_ds(ds, filename):
    iop = _g(ds, "ImageOrientationPatient")
    iop_vals = (
        [float(v) for v in iop] if (iop is not None and len(iop) == 6) else [None] * 6
    )

    ipp = _g(ds, "ImagePositionPatient")
    if ipp is not None and len(ipp) == 3:
        ipp_x, ipp_y, ipp_z = float(ipp[0]), float(ipp[1]), float(ipp[2])
    else:
        ipp_x = ipp_y = ipp_z = None

    return {
        "filename": filename,
        "sop_uid": _g(ds, "SOPInstanceUID", cast=str),
        "study_uid": _g(ds, "StudyInstanceUID", cast=str),
        "series_uid": _g(ds, "SeriesInstanceUID", cast=str),
        "patient_id": _g(ds, "PatientID", cast=str),
        "instance_number": _g(ds, "InstanceNumber", cast=int),
        "study_date": _g(ds, "StudyDate", cast=str),
        "acquisition_date": _g(ds, "AcquisitionDate", cast=str),
        "image_pos_x": ipp_x, "image_pos_y": ipp_y, "image_pos_z": ipp_z,
        "slice_location": _g(ds, "SliceLocation", cast=float),
        "iop_0": iop_vals[0], "iop_1": iop_vals[1], "iop_2": iop_vals[2],
        "iop_3": iop_vals[3], "iop_4": iop_vals[4], "iop_5": iop_vals[5],
        "gantry_tilt_deg": gantry_tilt_deg_from_iop(iop),
        "patient_position": _g(ds, "PatientPosition", cast=str),
        "pixel_spacing_x": _g(ds, "PixelSpacing", cast=float, idx=0),
        "pixel_spacing_y": _g(ds, "PixelSpacing", cast=float, idx=1),
        "slice_thickness": _g(ds, "SliceThickness", cast=float),
        "rows": _g(ds, "Rows", cast=int),
        "columns": _g(ds, "Columns", cast=int),
        "rescale_slope": _g(ds, "RescaleSlope", cast=float),
        "rescale_intercept": _g(ds, "RescaleIntercept", cast=float),
        "photometric_interpretation": _g(ds, "PhotometricInterpretation", cast=str),
        "bits_stored": _g(ds, "BitsStored", cast=int),
        "pixel_representation": _g(ds, "PixelRepresentation", cast=int),
        "window_center": _first(_g(ds, "WindowCenter"), cast=float),
        "window_width":  _first(_g(ds, "WindowWidth"),  cast=float),
        "manufacturer": _g(ds, "Manufacturer", cast=str),
        "manufacturer_model_name": _g(ds, "ManufacturerModelName", cast=str),
        "kvp": _g(ds, "KVP", cast=float),
        "xray_tube_current": _g(ds, "XRayTubeCurrent", cast=float),
        "exposure": _g(ds, "Exposure", cast=float),
        "convolution_kernel": _first(_g(ds, "ConvolutionKernel"), cast=str),
        "body_part_examined": _g(ds, "BodyPartExamined", cast=str),
        "error": None,
    }


def _canonical_name(path: Path) -> str:
    """Filename as stored in the CSV: the .dcm name without a trailing .gz."""
    return path.name[:-3] if path.name.endswith(".gz") else path.name


def extract_metadata(dcm_path):
    """One CSV row for a file; an unreadable file gives a row with only filename and error."""
    try:
        if dcm_path.suffix == ".gz":
            with gzip.open(dcm_path, "rb") as f:
                ds = pydicom.dcmread(f, stop_before_pixels=True)
        else:
            ds = pydicom.dcmread(str(dcm_path), stop_before_pixels=True)
        return _row_from_ds(ds, _canonical_name(dcm_path))
    except Exception as e:
        row = {col: None for col in COLUMNS}
        row["filename"] = _canonical_name(dcm_path)
        row["error"] = f"{type(e).__name__}: {e}"
        return row


def _append_rows(rows, csv_path: Path):
    df = pd.DataFrame(rows, columns=COLUMNS)
    df.to_csv(csv_path, mode="a", index=False, header=not csv_path.exists())


def build_metadata_index(dcm_dir, output_csv, n_workers=None, batch_size=5000):
    dcm_dir = Path(dcm_dir)
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    if n_workers is None:
        n_workers = min(os.cpu_count() or 4, 16)

    # .dcm and .dcm.gz; prefer .dcm when both exist
    by_name: dict[str, Path] = {}
    for f in dcm_dir.iterdir():
        if f.suffix == ".dcm" or f.name.endswith(".dcm.gz"):
            key = _canonical_name(f)
            if key not in by_name or f.suffix == ".dcm":
                by_name[key] = f
    all_files = sorted(by_name.values())
    print(f"Found {len(all_files)} DICOM files under {dcm_dir}")

    if output_csv.exists():                                  # resume
        done = set(pd.read_csv(output_csv, usecols=["filename"])["filename"].astype(str))
        all_files = [f for f in all_files if _canonical_name(f) not in done]
        print(f"Resuming: {len(all_files)} files not yet in {output_csv}.")

    if all_files:
        buf = []
        with Pool(n_workers) as pool:
            iterator = pool.imap_unordered(extract_metadata, all_files, chunksize=100)
            for row in tqdm(iterator, total=len(all_files)):
                buf.append(row)
                if len(buf) >= batch_size:
                    _append_rows(buf, output_csv)
                    buf.clear()
        if buf:
            _append_rows(buf, output_csv)

    df = pd.read_csv(output_csv)
    tilt = df["gantry_tilt_deg"].dropna()
    print(f"\nSaved metadata to {output_csv}")
    print(f"patients={df['patient_id'].nunique()}  "
          f"studies={df['study_uid'].nunique()}  "
          f"series={df['series_uid'].nunique()}  slices={len(df)}")
    print(f"failed={int(df['error'].notna().sum())}  "
          f"missing image_pos_z={int(df['image_pos_z'].isna().sum())}  "
          f"gantry tilt > 0.5 deg: {int((tilt > 0.5).sum())}/{len(tilt)} slices")
    return df


def autodetect_labels_csv(dcm_dir: Path) -> Path | None:
    """First of stage_2_train.csv, stage_1_train.csv in dcm_dir, then in its parent."""
    for d in (dcm_dir, dcm_dir.parent):
        for name in ("stage_2_train.csv", "stage_1_train.csv"):
            if (d / name).is_file():
                return d / name
    return None


def join_labels(metadata_csv, labels_csv):
    """Left-join the RSNA labels as 6 lbl_* columns; writes <metadata stem>_labeled.csv."""
    metadata_csv = Path(metadata_csv)
    output_csv = metadata_csv.with_name(f"{metadata_csv.stem}_labeled{metadata_csv.suffix}")

    lbl = pd.read_csv(labels_csv)
    parts = lbl["ID"].str.rsplit("_", n=1, expand=True)
    lbl["sop_uid"] = parts[0]
    lbl["subtype"] = parts[1]
    wide = (lbl.pivot_table(index="sop_uid", columns="subtype",
                            values="Label", aggfunc="first")
              .reindex(columns=list(HEMORRHAGE_SUBTYPES))
              .add_prefix("lbl_")
              .reset_index())

    df = pd.read_csv(metadata_csv)
    n_before = len(df)
    df = df.merge(wide, on="sop_uid", how="left")
    print(f"Joined: {df['lbl_any'].notna().sum()}/{n_before} slices matched a label row.")
    df.to_csv(output_csv, index=False)
    print(f"Wrote {output_csv}")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dcm_dir", required=True, help=".dcm / .dcm.gz directory")
    parser.add_argument("--output_csv", required=True, help="appended to if it exists")
    parser.add_argument("--labels_csv", default="auto",
                        help="stage_*_train.csv, 'auto' (search dcm_dir and its parent) or 'none'")
    parser.add_argument("--n_workers", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=5000, help="rows per CSV flush")
    args = parser.parse_args()

    build_metadata_index(
        dcm_dir=args.dcm_dir,
        output_csv=args.output_csv,
        n_workers=args.n_workers,
        batch_size=args.batch_size,
    )

    if args.labels_csv == "none":
        labels_path = None
    elif args.labels_csv == "auto":
        labels_path = autodetect_labels_csv(Path(args.dcm_dir))
        print(f"Labels: auto-detected {labels_path}")
    else:
        labels_path = Path(args.labels_csv)
    if labels_path is not None:
        join_labels(args.output_csv, labels_path)
