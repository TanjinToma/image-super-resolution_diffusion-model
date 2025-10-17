# Image Super-Resolution using Diffusion Models
This project implements **super-resolution for satellite and aerial images** using a **diffusion-based generative approach** inspired by **SR3 (Super-Resolution via Repeated Refinement, Google Research, 2021)**.
Unlike earlier PyTorch implementations of SR3, this work leverages **Hugging Face’s `diffusers` library** to construct the diffusion process and U-Net backbone in a **modular and reproducible** way.

Key benefits of the implementation:

*  **Standardized schedulers** – uses built-in DDPM/DPMSolver schedulers for stable and reproducible training.
* **PyTorch-native optimization** – integrates seamlessly with modern GPU acceleration and memory-efficient training.
* **Extensible design** – easy to modify architectures, plug in new schedulers, or adapt for conditional tasks.
* **Interoperability** – compatible with the broader Hugging Face ecosystem for diffusion and generative modeling research.

![Diffusion-based-super-resolution](SR_overveiw.png)
---

### Project Structure

```
image-super-resolution_diffusion-model/
│
├── image-super-resolution_diffusion-model_main.ipynb   # Main notebook (training, evaluation, visualization)
├── dataloader.py                                  # Dataset class for HR/LR image pairs (AID dataset)
├── train_SR.py                                    # SR3-style training loop using U-Net backbone and DDPM noise scheduler
├── inference_SR.py                                # Inference and visualization utilities
└── README.md
```

---

### Method Overview
The diffusion model progressively denoises a noisy high-resolution image conditioned on an upsampled low-resolution input. During training, Gaussian noise is added to HR targets at random timesteps, and the U-Net learns to predict the added noise. During inference, the model iteratively removes noise to generate the final super-resolved image. The method supports configurable **scaling factors (×2, ×3, ×4)** and evaluates reconstruction quality using **PSNR** and **SSIM** metrics. The entire framework is modular—separating **dataset handling, training, and inference** for clarity—and automatically saves model checkpoints and evaluation results for reproducibility.

---

### Requirements

Install dependencies (tested on Python 3.10, PyTorch 2.0+):

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install diffusers accelerate transformers tqdm pillow matplotlib torchmetrics scikit-image
pip install torchmetrics
```
---

### Dataset
The model was trained and tested on the **AID dataset (Aerial Image Dataset)**, available for download from the [official AID project page](https://captain-whu.github.io/AID/).
High-resolution aerial image patches from AID were downsampled using bicubic interpolation to generate corresponding low-resolution inputs for training the diffusion-based super-resolution model.

---

### Running the Project

All key steps — **dataset preparation, training, inference, and evaluation** — are included in the Jupyter notebook
`image-super-resolution_diffusion-model.ipynb`.

Simply open and run the notebook in order; it walks through:

* loading the dataset (AID),
* training the SR3-style diffusion model using a U-Net and DDPM noise scheduler,
* visualizing super-resolved outputs (bicubic vs SR3 vs ground truth), and
* computing **PSNR** and **SSIM** metrics with results saved automatically.

You can also use the modular scripts (`train_SR.py`, `inference_SR.py`, and `dataloader.py`) independently if you prefer to run or extend specific components.


