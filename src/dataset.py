import os
import torch
import random
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF


class LowLightDataset(Dataset):
    def __init__(self, low_dir, high_dir, size=256, is_train=True):
        self.low_dir = low_dir
        self.high_dir = high_dir
        self.size = size
        self.is_train = is_train
        self.filenames = sorted(os.listdir(low_dir))
        self.to_tensor = transforms.ToTensor()
        self.cache = {}

    def __len__(self):
        return len(self.filenames)

    def preload(self):
        print(f"Preloading dataset into memory ({len(self.filenames)} images)...", flush=True)
        for i in range(len(self.filenames)):
            low_path = os.path.join(self.low_dir, self.filenames[i])
            high_path = os.path.join(self.high_dir, self.filenames[i])
            self.cache[i] = (
                Image.open(low_path).convert('RGB'),
                Image.open(high_path).convert('RGB')
            )
        print("Preloading complete.", flush=True)

    def transform(self, low, high):
        if self.is_train:
            i, j, h, w = transforms.RandomCrop.get_params(low, output_size=(self.size, self.size))
            low = TF.crop(low, i, j, h, w)
            high = TF.crop(high, i, j, h, w)

            if random.random() > 0.5:
                low = TF.hflip(low)
                high = TF.hflip(high)

            if random.random() > 0.5:
                low = TF.vflip(low)
                high = TF.vflip(high)
        else:
            # IMPORTANT: no cropping for validation
            pass

        return self.to_tensor(low), self.to_tensor(high)

    def __getitem__(self, idx):
        if idx in self.cache:
            low_img, high_img = self.cache[idx]
        else:
            low_path = os.path.join(self.low_dir, self.filenames[idx])
            high_path = os.path.join(self.high_dir, self.filenames[idx])
            low_img = Image.open(low_path).convert('RGB')
            high_img = Image.open(high_path).convert('RGB')

        return self.transform(low_img, high_img)

