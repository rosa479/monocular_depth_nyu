import numpy as np
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
import torchvision.transforms.functional as TF
import random
import h5py


class NYUDepthDataset(Dataset):
    """
    NYU Depth V2 labeled dataset from nyu_depth_v2_labeled.mat.
    1449 RGB-D pairs. Standard split: 795 train / 654 test.

    The .mat file is MATLAB v7.3 (HDF5). Requires h5py.
    Images: (N, 3, W, H) in file → transposed to (N, H, W, 3)
    Depths: (N, W, H) in file → transposed to (N, H, W), in metres.
    """

    # standard NYU test indices (654 images), rest are train
    # from Eigen et al. split used by most papers
    TEST_INDICES = list(range(795, 1449))
    TRAIN_INDICES = list(range(0, 795))

    MAX_DEPTH = 10.0  # metres

    def __init__(self, mat_file, split='train', height=288, width=384):
        assert split in ('train', 'test')
        self.height = height
        self.width = width
        self.is_train = split == 'train'

        print(f"Loading NYU Depth V2 from {mat_file} ...")
        with h5py.File(mat_file, 'r') as f:
            indices = self.TRAIN_INDICES if self.is_train else self.TEST_INDICES
            # h5py fancy indexing requires sorted list
            self.images = np.array(f['images'][indices])   # (N, 3, W, H)
            self.depths = np.array(f['depths'][indices])   # (N, W, H)

        # h5py loads MATLAB arrays transposed: fix axes
        self.images = self.images.transpose(0, 3, 2, 1)   # (N, H, W, 3)
        self.depths = self.depths.transpose(0, 2, 1)       # (N, H, W)
        print(f"Loaded {len(self.images)} {split} pairs.")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = self.images[idx].astype(np.uint8)     # (H, W, 3)
        depth = self.depths[idx].astype(np.float32) # (H, W)

        img_t = TF.to_pil_image(img)
        depth_t = torch.from_numpy(depth).unsqueeze(0)  # (1, H, W)

        if self.is_train:
            # random horizontal flip
            if random.random() > 0.5:
                img_t = TF.hflip(img_t)
                depth_t = TF.hflip(depth_t)
            # random crop
            i, j, h, w = T.RandomCrop.get_params(
                img_t, output_size=(self.height, self.width))
            img_t = TF.crop(img_t, i, j, h, w)
            depth_t = TF.crop(depth_t, i, j, h, w)
            # colour jitter
            img_t = T.ColorJitter(0.2, 0.2, 0.2, 0.05)(img_t)
        else:
            img_t = TF.center_crop(img_t, (self.height, self.width))
            depth_t = TF.center_crop(depth_t, (self.height, self.width))

        img_tensor = TF.to_tensor(img_t)                   # (3, H, W) in [0,1]
        depth_tensor = torch.clamp(depth_t, 0, self.MAX_DEPTH)

        return img_tensor, depth_tensor
