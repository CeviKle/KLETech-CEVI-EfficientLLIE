import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from model import ResLNet
from dataset import LowLightDataset
import os
import time
import random
from piq import SSIMLoss


def gradient_loss(x, y):
    dx_x = torch.abs(x[:, :, :, :-1] - x[:, :, :, 1:])
    dx_y = torch.abs(y[:, :, :, :-1] - y[:, :, :, 1:])
    dy_x = torch.abs(x[:, :, :-1, :] - x[:, :, 1:, :])
    dy_y = torch.abs(y[:, :, :-1, :] - y[:, :, 1:, :])
    return torch.mean(torch.abs(dx_x - dx_y)) + torch.mean(torch.abs(dy_x - dy_y))


def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Started Training on: {device}")

    train_root = "data/train"

    low_dir = os.path.join(train_root, "low")
    norm_dir = os.path.join(train_root, "normal")

    all_filenames = sorted(os.listdir(low_dir))
    random.seed(42)
    random.shuffle(all_filenames)

    val_size = int(len(all_filenames) * 0.1)
    train_filenames = all_filenames[val_size:]
    val_filenames = all_filenames[:val_size]

    train_dataset = LowLightDataset(low_dir, norm_dir, size=256, is_train=True)
    train_dataset.filenames = train_filenames
    train_dataset.preload()

    val_dataset = LowLightDataset(low_dir, norm_dir, size=None, is_train=False)
    val_dataset.filenames = val_filenames
    val_dataset.preload()

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)

    model = ResLNet().to(device)

    criterion_l1 = nn.L1Loss()
    criterion_ssim = SSIMLoss(data_range=1.0)

    optimizer = optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=120, eta_min=1e-6)

    epochs = 150
    best_ssim = 0

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        epoch_ssim = 0
        start_time = time.time()

        for low, high in train_loader:
            low, high = low.to(device), high.to(device)

            optimizer.zero_grad()
            output = model(low)

            loss_l1 = criterion_l1(output, high)
            loss_ssim_val = criterion_ssim(output, high)
            loss_grad = gradient_loss(output, high)

            loss = 0.75 * loss_ssim_val + 0.2 * loss_l1 + 0.05 * loss_grad

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            epoch_ssim += (1 - loss_ssim_val).item()

        scheduler.step()

        avg_train_ssim = epoch_ssim / len(train_loader)

        model.eval()
        total_val_ssim = 0

        with torch.no_grad():
            for v_low, v_high in val_loader:
                v_low, v_high = v_low.to(device), v_high.to(device)
                v_out = model(v_low)
                total_val_ssim += (1 - criterion_ssim(v_out, v_high)).item()

        current_val_ssim = total_val_ssim / len(val_loader)
        elapsed = time.time() - start_time

        print(f"Epoch [{epoch+1}/{epochs}] "
              f"Train SSIM: {avg_train_ssim:.4f} "
              f"Val SSIM: {current_val_ssim:.4f} "
              f"Time: {elapsed:.1f}s")

        if current_val_ssim > best_ssim:
            best_ssim = current_val_ssim
            torch.save(model.state_dict(), "model_best.pth")
            print(f"--> Best Model Saved (Val SSIM: {best_ssim:.4f})")

    print("Training Complete.")


if __name__ == "__main__":
    train()
