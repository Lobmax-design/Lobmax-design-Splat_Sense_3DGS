import os
import cv2
import numpy as np
import torch
import argparse
from sam2.build_sam import build_sam2
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

# 0. Parse Arguments
parser = argparse.ArgumentParser(description="SAM 2 Automatic Masking with 50% Downscale Optimization")
parser.add_argument("--source_path", type=str, required=True, help="Path to project directory")
args = parser.parse_args()

# 1. Setup paths
video_dir = os.path.join(args.source_path, "input")
output_dir = os.path.join(args.source_path, "masks")
os.makedirs(output_dir, exist_ok=True)

# Model configuration
checkpoint = "./sam2.1_hiera_large.pt"
model_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"

# 2. Initialize SAM 2
device = "cuda" if torch.cuda.is_available() else "cpu"
sam2 = build_sam2(model_cfg, checkpoint, device=device, apply_postprocessing=True)

# Automatic Mask Generator Settings
mask_generator = SAM2AutomaticMaskGenerator(
    model=sam2,
    points_per_side=32,
    points_per_batch=128,
    pred_iou_thresh=0.8,
    stability_score_thresh=0.92,
    min_mask_region_area=100
)

# Area Filter for 1080p (adjusted from 4K threshold)
# 1080 * 1920 = ~2M pixels. 200k is ~10% of the downscaled frame.
MAX_AREA_THRESHOLD_SMALL = 200000 

# 3. Processing Loop with Downscaling
image_files = sorted([f for f in os.listdir(video_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])

print(f"Starting optimized processing on {len(image_files)} images...")

with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    for i, filename in enumerate(image_files):
        img_path = os.path.join(video_dir, filename)
        image_4k = cv2.imread(img_path)
        h_orig, w_orig = image_4k.shape[:2]

        # STEP A: Downscale to 50% (1080p) to prevent OOM
        # 3840x2160 -> 1920x1080
        image_small = cv2.resize(image_4k, (w_orig // 2, h_orig // 2), interpolation=cv2.INTER_AREA)
        image_small_rgb = cv2.cvtColor(image_small, cv2.COLOR_BGR2RGB)
        
        # STEP B: Generate masks on the smaller image
        masks = mask_generator.generate(image_small_rgb)
        
        # STEP C: Combine and Filter on the small canvas
        combined_mask_small = np.zeros(image_small.shape[:2], dtype=np.uint8)
        for mask_data in masks:
            if mask_data['area'] < MAX_AREA_THRESHOLD_SMALL:
                combined_mask_small[mask_data['segmentation']] = 255
        
        # STEP D: Upscale the final mask back to 4K
        # Use INTER_NEAREST to keep the mask borders clean and binary (0 or 255)
        combined_mask_4k = cv2.resize(combined_mask_small, (w_orig, h_orig), interpolation=cv2.INTER_NEAREST)
        
        # Save output
        out_name = f"mask_{i:04d}.png"
        out_path = os.path.join(output_dir, out_name)
        cv2.imwrite(out_path, combined_mask_4k)
        
        if i % 5 == 0:
            print(f"Progress: {i}/{len(image_files)} frames. VRAM Safe.")

print(f"Success! Optimized masks saved to {output_dir}")