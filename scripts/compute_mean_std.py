"""Compute the per-channel mean and std of a directory of images.

Usage:
    python scripts/compute_mean_std.py --img-dir Sages_Challenge_2025/images
"""
import argparse
import glob
import os

import numpy as np
from PIL import Image
from tqdm import tqdm

EXTENSIONS = ["jpg", "jpeg", "png"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--img-dir", default="Sages_Challenge_2025/images")
    args = p.parse_args()

    files = []
    for ext in EXTENSIONS:
        files.extend(glob.glob(os.path.join(args.img_dir, f"*.{ext}")))
    if not files:
        raise SystemExit(f"No images found in {args.img_dir}")

    n_pixels = 0
    sum_channels = np.zeros(3, dtype=np.float64)
    sum_sq = np.zeros(3, dtype=np.float64)

    for img_path in tqdm(files):
        arr = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.float64) / 255.0
        pixels = arr.reshape(-1, 3)
        n_pixels += pixels.shape[0]
        sum_channels += pixels.sum(axis=0)
        sum_sq += (pixels ** 2).sum(axis=0)

    mean = sum_channels / n_pixels
    std = np.sqrt(sum_sq / n_pixels - mean ** 2)
    print("mean:", mean.round(3).tolist())
    print("std :", std.round(3).tolist())


if __name__ == "__main__":
    main()
