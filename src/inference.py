import torch
import torchvision.transforms as transforms
from PIL import Image
from model import ResLNet
import os
import sys
import glob
import zipfile


def enhance_folder(input_dir, model_path, output_dir):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Running inference on: {device}")

    # Load model
    model = ResLNet().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    os.makedirs(output_dir, exist_ok=True)

    # Sort files to preserve ordering
    image_list = sorted(
        glob.glob(os.path.join(input_dir, "*.jpg")) +
        glob.glob(os.path.join(input_dir, "*.png"))
    )

    print(f"Found {len(image_list)} images.")

    if len(image_list) != 49:
        print("WARNING: Expected 49 validation images.")

    transform = transforms.ToTensor()

    with torch.no_grad():
        for img_path in image_list:
            img_name = os.path.basename(img_path)

            img = Image.open(img_path).convert('RGB')
            img_tensor = transform(img).unsqueeze(0).to(device)

            enhanced = model(img_tensor)

            enhanced = enhanced.squeeze(0).clamp(0, 1).cpu()
            result_img = transforms.ToPILImage()(enhanced)

            result_img.save(os.path.join(output_dir, img_name))

            print(f"Processed: {img_name}")

    print("All images processed.")
    create_submission(output_dir)


def create_submission(output_dir, zip_name="submission.zip"):
    print(f"Creating submission zip: {zip_name}")

    with zipfile.ZipFile(zip_name, 'w', zipfile.ZIP_DEFLATED) as zipf:
        files = sorted(os.listdir(output_dir))

        for file in files:
            if file.lower().endswith(('.jpg', '.png')):
                file_path = os.path.join(output_dir, file)
                zipf.write(file_path, file)  # Add to root of ZIP

    print("Submission ZIP created successfully.")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python inference.py <input_dir> <model_path> [output_dir]")
        sys.exit(1)

    input_dir = sys.argv[1]
    model_path = sys.argv[2]
    output_dir = sys.argv[3] if len(sys.argv) > 3 else "results"

    enhance_folder(input_dir, model_path, output_dir)

