"""Remove scanner support hardware (head holder / table) from head CT.

3D connected components above SOLID_HU: the largest is the patient, every other
one of at least MIN_VOXELS is set to air.
"""
import numpy as np
import torch
from scipy import ndimage
from monai.data import MetaTensor
from monai.transforms import MapTransform

AIR_HU = -1000.0
SOLID_HU = -300.0        # above air, below fat
MIN_VOXELS = 400


def remove_support(vol):
    """vol: (D,H,W) raw HU -> cleaned."""
    v = np.asarray(vol)
    solid = v > SOLID_HU
    lab, n = ndimage.label(solid)
    if n < 2:
        return v

    sizes = np.array(ndimage.sum(solid, lab, range(1, n + 1)))
    patient = 1 + int(np.argmax(sizes))
    drop = [i + 1 for i in range(n) if i + 1 != patient and sizes[i] >= MIN_VOXELS]
    if not drop:
        return v

    out = v.copy()
    out[np.isin(lab, drop)] = AIR_HU
    return out


class RemoveSupportd(MapTransform):
    """Dict transform for `remove_support`; run on raw HU, before intensity scaling."""

    def __call__(self, data):
        d = dict(data)
        for key in self.key_iterator(d):
            img = d[key]
            out = img.detach().cpu().numpy().copy()
            for c in range(out.shape[0]):
                out[c] = remove_support(out[c])
            d[key] = MetaTensor(torch.as_tensor(out, dtype=img.dtype),
                                meta=img.meta, applied_operations=img.applied_operations)
        return d
