import torch
import torch.nn.functional as F
import os
import numpy as np
from PIL import Image
from torchvision import transforms
import argparse 

# Parse command line arguments
parser = argparse.ArgumentParser(description="Extract DINOv2 features from input images")
parser.add_argument("--source_path", type=str, required=True, help="Path to the source directory containing input images")
args = parser.parse_args()

# Set up input and output directories
input_dir  = os.path.join(args.source_path, "input")
output_dir = os.path.join(args.source_path, "features")
os.makedirs(output_dir, exist_ok=True)

# Load DINOv2 model (ViT-L provides good balance for 8GB VRAM)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dinov2_vitl14 = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14').to(device)
dinov2_vitl14.eval()

# Prepare image transformation pipeline
transform = transforms.Compose([
    transforms.Resize((518, 518)), # Size must be a multiple of 14 for DINOv2
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

print("Extracting DINOv2 Features...")
with torch.no_grad():
    for img_name in os.listdir(input_dir):
        if not img_name.endswith(".jpg"): continue
        
        img_path = os.path.join(input_dir, img_name)
        img = Image.open(img_path).convert('RGB')
        img_t = transform(img).unsqueeze(0).to(device)
        
        # Extract feature vectors from the image
        features = dinov2_vitl14.get_intermediate_layers(img_t, n=1)[0] 
        # Output shape: [1, 1369, 1024] for 518x518 images
        
        # Save features as compressed file
        out_name = os.path.splitext(img_name)[0] + ".npy"
        np.save(os.path.join(output_dir, out_name), features.cpu().numpy())
        print(f"Processed {img_name}")

print(f"Success! Features saved to {output_dir}")