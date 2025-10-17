#!/usr/bin/env python3
# -*- coding: utf-8 -*-


import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os

# ============================================================
# 1. Dataset: AID HR/LR pairs (grayscale SR setup)
# ============================================================
class AIDSRGrayDataset(Dataset):
    def __init__(self, hr_root, lr_root, hr_size=128, scale=3):
        self.hr_files = []
        self.lr_files = []
        for root, _, files in os.walk(hr_root):
            for f in files:
                if f.lower().endswith(('jpg', 'png', 'jpeg')):
                    self.hr_files.append(os.path.join(root, f))
                    self.lr_files.append(os.path.join(lr_root, os.path.relpath(root, hr_root), f))

        # For grayscale, each image will be 1×H×W
        self.hr_transform = transforms.Compose([
            transforms.Resize((hr_size, hr_size)),
            transforms.ToTensor(),          # gives [1, H, W] in [0, 1]
        ])
        self.lr_transform = transforms.Compose([
            transforms.Resize((hr_size // scale, hr_size // scale)),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.hr_files)

    def __getitem__(self, idx):
        hr = Image.open(self.hr_files[idx]).convert('L')   # ← grayscale
        lr = Image.open(self.lr_files[idx]).convert('L')   # ← grayscale
        return {
            'hr': self.hr_transform(hr),
            'lr': self.lr_transform(lr)
        }
