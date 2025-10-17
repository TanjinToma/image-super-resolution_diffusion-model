#!/usr/bin/env python3
# -*- coding: utf-8 -*-



import os
import torch
import torch.nn.functional as F
from tqdm import tqdm
from math import log10
from torchmetrics.functional import structural_similarity_index_measure as ssim_metric
import matplotlib.pyplot as plt
import torchvision.transforms as T



# ============================================================
# 1. Inference function
# ============================================================
@torch.no_grad()
def infer(model, lr_image, noise_scheduler, num_inference_steps=100, device="cuda"):
    model.eval()
    noise_scheduler.set_timesteps(num_inference_steps)

    # Fix random seed for reproducibility
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    # Ensure lr_image shape = [1, H, W]
    if lr_image.dim() == 3:
        lr_image = lr_image.unsqueeze(0).to(device)

    # Upsample LR → HR (e.g., 128×128)
    lr_upsampled = F.interpolate(lr_image, size=(128, 128), mode='bicubic', align_corners=False)

    # Initialize random noise of same size
    noisy = torch.randn_like(lr_upsampled, device=device)

    # Reverse diffusion
    for t in tqdm(noise_scheduler.timesteps, desc="Sampling"):
        model_input = torch.cat([noisy, lr_upsampled], dim=1)
        noise_pred = model(model_input, t).sample
        noisy = noise_scheduler.step(noise_pred, t, noisy).prev_sample

    sr = noisy.clamp(0, 1).squeeze(0)
    return sr




# ============================================================
# 2. Visualization + metric computation
# ============================================================
def visualize_sr_result(model, dataset, noise_scheduler, device="cuda", save_dir=None, plot_res=False, sample_idx=0):
    model.eval()
    sample = dataset[sample_idx]
    hr = sample['hr'].to(device)
    lr = sample['lr'].to(device)

    # Upsample LR for comparison
    lr_upsampled = F.interpolate(lr.unsqueeze(0), size=hr.shape[-2:], mode='bicubic', align_corners=False)

    # Run diffusion inference
    sr = infer(model, lr, noise_scheduler=noise_scheduler, device=device)

    # ====== Compute PSNR ======
    def compute_psnr(img1, img2):
        mse = F.mse_loss(img1, img2)
        if mse == 0:
            return float('inf')
        return 10 * log10(1.0 / mse.item())

    psnr_sr = compute_psnr(sr, hr)
    psnr_bicubic = compute_psnr(lr_upsampled.squeeze(0), hr)

    # ====== Compute SSIM ======
    ssim_sr = ssim_metric(sr.unsqueeze(0), hr.unsqueeze(0), data_range=1.0)
    ssim_bicubic = ssim_metric(lr_upsampled, hr.unsqueeze(0), data_range=1.0)

    print(f"🔹 SR3 Output: PSNR={psnr_sr:.2f} dB | SSIM={ssim_sr:.4f}")
    print(f"🔸 Bicubic:    PSNR={psnr_bicubic:.2f} dB | SSIM={ssim_bicubic:.4f}")
    
    
    # Convert tensors to PIL for visualization
    to_pil = T.ToPILImage()
    lr_img = to_pil(lr_upsampled.squeeze().cpu())
    sr_img = to_pil(sr.cpu())
    hr_img = to_pil(hr.cpu())

    # ===============================
    # Plot comparison (grayscale)
    # ===============================
    if plot_res:
        plt.figure(figsize=(12, 4))
        plt.subplot(1, 3, 1)
        plt.imshow(lr_img, cmap='gray')
        plt.title(f"Bicubic\nPSNR={psnr_bicubic:.2f} dB\nSSIM={ssim_bicubic:.3f}")
        plt.axis("off")

        plt.subplot(1, 3, 2)
        plt.imshow(sr_img, cmap='gray')
        plt.title(f"SR3 Output\nPSNR={psnr_sr:.2f} dB\nSSIM={ssim_sr:.3f}")
        plt.axis("off")

        plt.subplot(1, 3, 3)
        plt.imshow(hr_img, cmap='gray')
        plt.title("Ground Truth HR")
        plt.axis("off")

        plt.tight_layout()
        plt.show()

    # ===============================
    # Optional saving
    # ===============================
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        lr_img.save(os.path.join(save_dir, f"lr_{sample_idx}.png"))
        sr_img.save(os.path.join(save_dir, f"sr_{sample_idx}.png"))
        hr_img.save(os.path.join(save_dir, f"hr_{sample_idx}.png"))

    # Return metrics for logging
    return {
        "PSNR_SR": psnr_sr,
        "SSIM_SR": ssim_sr.item(),
    }

    