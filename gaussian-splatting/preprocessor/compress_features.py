import numpy as np
import os
from sklearn.decomposition import IncrementalPCA
from tqdm import tqdm
import argparse

# Get the source directory from command line arguments
parser = argparse.ArgumentParser(description="Compress DINOv2 features using Incremental PCA")
parser.add_argument("--source_path", type=str, required=True, help="Path to the source directory containing features and output folders")
args = parser.parse_args()

# Set up input and output directories
input_dir  = os.path.join(args.source_path, "features")
output_dir = os.path.join(args.source_path, "features_pca")
os.makedirs(output_dir, exist_ok=True)

# Find all feature files to process
feature_files = [f for f in os.listdir(input_dir) if f.endswith('.npy')]
feature_files.sort()

if not feature_files:
    print(f"Error: No .npy files found in {input_dir}")
    exit()

# Train PCA model on all features
# Reduce from 1024 dimensions to 32 dimensions for faster processing
n_components = 32
ipca = IncrementalPCA(n_components=n_components, batch_size=10)

print(f"Training PCA on {len(feature_files)} files...")
for f in tqdm(feature_files):
    feat = np.load(os.path.join(input_dir, f))
    
    # Flatten spatial dimensions so each patch is treated as one data point
    feat_flattened = feat.reshape(-1, 1024)
    
    # Train PCA incrementally with this file's data
    ipca.partial_fit(feat_flattened)

# Compress all features using the trained PCA model
print(f"Compressing features and saving to {output_dir}...")
for f in tqdm(feature_files):
    feat = np.load(os.path.join(input_dir, f))
    original_shape = feat.shape
    
    feat_flattened = feat.reshape(-1, 1024)
    
    # Reduce to 32 dimensions
    compressed = ipca.transform(feat_flattened)
    
    # Reshape back to original spatial structure
    compressed_reshaped = compressed.reshape(original_shape[0], original_shape[1], n_components)
    
    # Save as float32 to reduce file size and memory usage
    out_path = os.path.join(output_dir, f)
    np.save(out_path, compressed_reshaped.astype(np.float32))

print("Done! All features compressed successfully!")