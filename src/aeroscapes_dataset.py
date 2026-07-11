import os
import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset

AEROSCAPES_RISK_SCORES = {
    0: 0.85, 1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0,
    5: 0.85, 6: 1.0, 7: 0.90, 8: 0.80, 9: 0.30,
    10: 0.75, 11: 1.0
}

class AeroscapesDataset(Dataset):
    def __init__(self, root_dir, split='val', transform=None, mask_transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.mask_transform = mask_transform
        split_file = os.path.join(root_dir, 'ImageSets', f'{split}.txt')
        with open(split_file, 'r') as f:
            stems = [line.strip() for line in f.readlines()]
        self.pairs = [
            (os.path.join(root_dir, 'JPEGImages', f'{stem}.jpg'),
             os.path.join(root_dir, 'SegmentationClass', f'{stem}.png'))
            for stem in stems
        ]

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_path, mask_path = self.pairs[idx]
        image = Image.open(img_path).convert('RGB')
        mask = Image.open(mask_path)
        if self.transform:
            image = self.transform(image)
        if self.mask_transform:
            mask = self.mask_transform(mask)
        mask = torch.tensor(np.array(mask), dtype=torch.int64)
        return image, mask