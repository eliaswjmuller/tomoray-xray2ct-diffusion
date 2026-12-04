"""Replace out-of-FOV padding (exactly 0 HU in the internal brain CTs) with air."""
import numpy as np
import torch
from scipy import ndimage
from monai.data import MetaTensor
from monai.transforms import MapTransform

AIR_HU = -1000.0


def fill_fov_padding(vol):
    """Border-connected voxels at exactly 0 HU -> air."""
    v = np.asarray(vol)
    lab, _ = ndimage.label(v == 0.0)
    faces = [lab[0], lab[-1], lab[:, 0], lab[:, -1], lab[:, :, 0], lab[:, :, -1]]
    border = np.unique(np.concatenate([f.ravel() for f in faces]))
    border = border[border != 0]
    if border.size == 0:
        return v
    out = v.copy()
    out[np.isin(lab, border)] = AIR_HU
    return out


class FillFOVPaddingd(MapTransform):
    """Dict transform for `fill_fov_padding`; run on raw HU, before any resampling."""

    def __call__(self, data):
        d = dict(data)
        for key in self.key_iterator(d):
            img = d[key]
            out = img.detach().cpu().numpy().copy()
            for c in range(out.shape[0]):                    # channel-first
                out[c] = fill_fov_padding(out[c])
            d[key] = MetaTensor(torch.as_tensor(out, dtype=img.dtype),
                                meta=img.meta, applied_operations=img.applied_operations)
        return d
