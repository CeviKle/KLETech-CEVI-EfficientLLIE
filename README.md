# NTIRE 2026 Efficient Low-Light Image Enhancement Submission

## Overview

This repository provides a lightweight deep learning model (**ResLNet**) for enhancing low-light images.

The model is designed to:
* Improve visibility in low-light conditions
* Preserve image details and colors
* Maintain a **model size below 1 MB** (as required by the challenge)

---

## Model Summary

* **Architecture**: ResLNet (Residual Lightweight Network)
* **Key Features**:
  * Depthwise separable convolutions (efficient computation)
  * Residual learning (stable enhancement)
  * SE attention (channel importance)
  * Global illumination scaling
* **Model Size**: **< 1 MB**
* **Precision**: FP32
* **Runs on**: CPU or GPU

---

## Requirements

Install dependencies using:
```bash
pip install -r requirements.txt
```

Required libraries:
* `torch >= 1.9`
* `torchvision >= 0.10`
* `Pillow`
* `piq`

---

## Folder Structure (IMPORTANT)

For inference, your input folder must look like this:
```text
input_folder/
│
├── image1.jpg
├── image2.png
├── image3.jpeg
└── ...
```
> **Note**: Do NOT pass a parent folder that contains subfolders. Pass the folder that directly contains the images.

The repository project structure is as follows:
```text
ResLNet-Low-Light-Enhancement/
├── src/
│   ├── dataset.py      # Dataset loader
│   ├── model.py        # Network architecture
│   ├── train.py        # Training script
│   └── inference.py    # Inference script
├── weights/
│   └── model_best.pth  # Trained model weights (< 1 MB)
├── docs/
│   └── architecture.png
├── requirements.txt
└── README.md
```

---

## How to Run Inference

Run this command from the root of the repository:

```bash
python src/inference.py <input_dir> weights/model_best.pth <output_dir>
```

---

## Example (Linux / Server)
```bash
python src/inference.py /home/user/data/test/low weights/model_best.pth results
```

## Example (Windows)
```bash
python src/inference.py "C:\Users\user\Downloads\low_images" weights/model_best.pth output
```

---

## Input

* Directory containing low-light RGB images
* Supported formats: `.jpg`, `.jpeg`, `.png`, `.bmp`
* File extensions are case-insensitive.

---

## Output

* Enhanced images saved in the output directory
* Output filenames match input filenames exactly
* Output images are in RGB format

---

## Execution Details

* Automatically uses GPU if available
* Falls back to CPU if GPU is not available
* Processes images sequentially
* No resizing or cropping is applied during inference

---

## Notes

* All three command-line arguments are required (`input_dir`, `model_path`, `output_dir`).
* The script exits with an error if no valid images are found.
* This repository contains the complete training code and project structure, expanding upon the minimal inference package submitted during the challenge phase.
