import os

from torch.utils.data import Dataset
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    ScaleIntensityRanged,
    Resized,
    RandRotate90d,
    RandFlipd,
    RandZoomd,
    Orientationd,
    ToTensord,
)

from data.fov_pad import FillFOVPaddingd
from data.support_removal import RemoveSupportd


class VerseDataset(Dataset):
    def __init__(self, root_dir, split="train", spatial_size=(128, 128, 128), data_list=None,
                 hu_min=-300.0, hu_max=1000.0):
        """[hu_min, hu_max] is the HU window mapped onto [-1,1]."""
        self.spatial_size = spatial_size
        self.image_paths = [os.path.join(root_dir, f) for f in data_list]

        # raw HU, before resampling and windowing
        self.load = Compose([
            LoadImaged(keys=["image"]),
            EnsureChannelFirstd(keys=["image"]),
            Orientationd(keys=["image"], axcodes="RAS"),
            # 0 HU out-of-FOV pad; must run on raw HU
            FillFOVPaddingd(keys=["image"]),
            # scanner-specific head holder
            RemoveSupportd(keys=["image"]),
        ])

        augmentations = []
        if split == 'train':
            augmentations = [
                RandFlipd(keys=["image"], prob=0.5, spatial_axis=0),
                RandFlipd(keys=["image"], prob=0.5, spatial_axis=1),
                RandRotate90d(keys=["image"], prob=0.5, spatial_axes=(0, 1)),
                RandZoomd(keys=["image"], prob=0.3, min_zoom=0.9, max_zoom=1.1),
            ]

        self.transforms = Compose(self.resample_window(hu_min, hu_max)
                                  + augmentations + [ToTensord(keys=["image"])])

    def resample_window(self, hu_min, hu_max, window_first=False):
        """Resample raw HU, then window to [-1,1]; window_first=True is the DRR render order."""
        window = ScaleIntensityRanged(keys=["image"], a_min=hu_min, a_max=hu_max,
                                      b_min=-1.0, b_max=1.0, clip=True)
        if window_first:
            return [window, Resized(keys=["image"], spatial_size=self.spatial_size, mode="trilinear")]
        return [Resized(keys=["image"], spatial_size=self.spatial_size, mode="trilinear",
                        anti_aliasing=True), window]

    def load_raw(self, idx):
        """Raw-HU volume dict, before resampling."""
        return self.load({"image": self.image_paths[idx]})

    def finish(self, raw, hu_min, hu_max, window_first=False):
        """load_raw output -> (1,D,H,W) in [-1,1], no augmentation."""
        d = Compose(self.resample_window(hu_min, hu_max, window_first)
                    + [ToTensord(keys=["image"])])({"image": raw["image"]})
        return d["image"].permute(0, 3, 2, 1).float()

    def __len__(self):
        return len(self.image_paths)

    def get_filename(self, idx):
        return os.path.basename(self.image_paths[idx])[:-len(".nii.gz")]

    def __getitem__(self, idx):
        d = self.transforms(self.load_raw(idx))
        return {"image": d["image"].permute(0, 3, 2, 1).float()}
