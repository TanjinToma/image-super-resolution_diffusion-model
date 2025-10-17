#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from tqdm import tqdm

# ============================================================
# 3. Training Loop (Grayscale SR3 + LR scheduler)
# ============================================================
def train(model, dataset, noise_scheduler, num_epochs=10, batch_size=4, lr=2e-5, save_dir=None, device="cuda"):
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    model.to(device)
    model.train()

    for epoch in range(num_epochs):
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}")
        for batch in pbar:
            # --------------------------------------------------
            # Load grayscale HR/LR pairs [B,1,H,W]
            # --------------------------------------------------
            hr = batch['hr'].to(device)
            lr_img = batch['lr'].to(device)

            # Generate noise and timesteps
            noise = torch.randn_like(hr)
            timesteps = torch.randint(
                0, noise_scheduler.num_train_timesteps,
                (hr.size(0),), device=device
            ).long()

            # Add noise to HR target (forward diffusion)
            noisy_hr = noise_scheduler.add_noise(hr, noise, timesteps)

            # --------------------------------------------------
            # Condition on upsampled LR image
            # --------------------------------------------------
            lr_upsampled = F.interpolate(
                lr_img, size=noisy_hr.shape[-2:], mode='bicubic', align_corners=False
            )

            # Concatenate 1-channel noisy HR + 1-channel LR → [B,2,H,W]
            model_input = torch.cat([noisy_hr, lr_upsampled], dim=1)

            # Predict noise and compute loss
            noise_pred = model(model_input, timesteps).sample
            loss = F.mse_loss(noise_pred, noise)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            pbar.set_postfix({'loss': loss.item()})

        # --------------------------------------------------
        # Scheduler and checkpoint
        # --------------------------------------------------
        lr_scheduler.step()
        save_path = os.path.join(save_dir, f"sr3_epoch{epoch+1}.pt")
        torch.save(model.state_dict(), save_path)

        print(f"✅ Epoch {epoch+1}/{num_epochs} | Loss: {loss.item():.6f} | LR: {lr_scheduler.get_last_lr()[0]:.6f}")
