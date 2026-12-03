import os

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset


class MultiLabelDataset(Dataset):
    """Video-level dataset for multi-label CVS classification.

    Each item is one video: all of its annotated frames, sorted by frame index,
    together with per-frame labels.

    Expects ``{csv_dir}/{mode}.csv`` with columns:
        frame_name, video, c1, c2, c3, c1_soft, c2_soft, c3_soft
    where ``frame_name`` is ``{video}_{frame_idx}`` and the image file is
    ``{img_dir}/{frame_name}{img_ext}``.
    """

    def __init__(self, csv_dir, img_dir, mode="train", transform=None, img_ext=".jpg"):
        self.data = pd.read_csv(os.path.join(csv_dir, f"{mode}.csv"))
        self.img_dir = img_dir
        self.transform = transform
        self.img_ext = img_ext

        self.data["frame_idx"] = self.data["frame_name"].str.split("_").str[-1].astype(int)
        self.videos = self.data["video"].unique().tolist()

        # Group frames by video, ordered in time
        self.video_groups = {}
        for video, video_data in self.data.groupby("video", sort=False):
            video_data = video_data.sort_values(by="frame_idx")
            self.video_groups[video] = {
                "frame_names": video_data["frame_name"].tolist(),
                "hard_labels": video_data[["c1", "c2", "c3"]].values.astype(float),
                "soft_labels": video_data[["c1_soft", "c2_soft", "c3_soft"]].values.astype(float),
            }

    def __len__(self):
        return len(self.videos)

    def __getitem__(self, idx):
        video_name = self.videos[idx]
        group = self.video_groups[video_name]

        frames = []
        for frame_name in group["frame_names"]:
            img_path = os.path.join(self.img_dir, frame_name + self.img_ext)
            image = Image.open(img_path).convert("RGB")
            if self.transform:
                image = self.transform(image)
            frames.append(image)

        return {
            "image": torch.stack(frames),                                            # [T, 3, H, W]
            "hard_labels": torch.tensor(group["hard_labels"], dtype=torch.float32),  # [T, 3]
            "soft_labels": torch.tensor(group["soft_labels"], dtype=torch.float32),  # [T, 3]
            "video": video_name,
        }
