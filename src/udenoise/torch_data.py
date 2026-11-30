"""torch Dataset of random noisy/clean patches (blind Gaussian noise)."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from .data import add_gaussian, dihedral, load_gray, random_patch


class PatchDataset(Dataset):
    """Each item: a random patch of a random training image, a random flip/rotation, and Gaussian
    noise with sigma ~ U(sigma_range) on the 0-255 scale. Images are held in memory (Train400 is
    400 images of 180x180)."""

    def __init__(self, files, patch: int = 48, sigma_range=(0.0, 55.0), length: int = 51200):
        self.images = [load_gray(f) for f in files]
        small = [i for i, im in enumerate(self.images) if min(im.shape) < patch]
        if small:
            raise ValueError(f"{len(small)} training image(s) smaller than patch {patch}")
        self.patch, self.sigma_range, self.length = patch, sigma_range, length

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, i: int):
        # torch seeds every DataLoader worker differently, so draw the numpy seed from torch
        rng = np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,))))
        img = self.images[int(rng.integers(len(self.images)))]
        clean = np.ascontiguousarray(
            dihedral(random_patch(img, self.patch, rng), int(rng.integers(8)))
        )
        sigma = float(rng.uniform(*self.sigma_range))
        noisy = add_gaussian(clean, sigma, rng)
        return torch.from_numpy(noisy[None]), torch.from_numpy(clean[None]), torch.tensor(sigma)
