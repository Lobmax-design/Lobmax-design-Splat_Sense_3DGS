"""
prepare_scene.py – Semantic 3DGS Brain Transplant
==================================================
Loads a trained Gaussian Splatting .ply file, extracts semantic features,
clusters them with DBSCAN, and adds an 'object_id' column to each point.

For large point clouds (>50,000 points):
  DBSCAN runs on a random sample, then a KNeighborsClassifier labels the rest.
  This prevents memory issues while maintaining accuracy.

Output: point_cloud_with_objects.ply
"""

import os
import sys
import argparse
import warnings
import numpy as np
from plyfile import PlyData, PlyElement
from sklearn.cluster import DBSCAN
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import normalize

warnings.filterwarnings("ignore", category=UserWarning)

# Configuration constants
DBSCAN_EPS         = 0.5
DBSCAN_MIN_SAMPLES = 50
SAMPLE_THRESHOLD   = 50_000
SAMPLE_SIZE        = 50_000
KNN_NEIGHBORS      = 5
NOISE_LABEL        = -1
RANDOM_SEED        = 42


# Step 1 – Load the PLY file

def load_ply(path: str) -> PlyData:
    if not os.path.isfile(path):
        sys.exit(f"[ERROR] Input file not found: {path}\n"
                 "        Set --input to override the default path.")
    print(f"[1/4] Loading  →  {path}")
    ply = PlyData.read(path)
    n_pts = len(ply["vertex"])
    print(f"      {n_pts:,} vertices found.")
    return ply


# Step 2 – Extract semantic features from the PLY

def extract_semantic_features(ply: PlyData) -> np.ndarray:
    """
    Look for semantic feature columns in this order:
      1. f_s_0 … f_s_31   (custom semantic features)
      2. f_rest_0 … f_rest_31  (fallback option)

    Returns an (N, 32) array of features.
    """
    vertex     = ply["vertex"]
    all_props  = [p.name for p in vertex.properties]

    print("[2/4] Looking for semantic feature columns …")

    # Check for f_s_ columns first
    fs_cols = sorted([c for c in all_props if c.startswith("f_s_")],
                     key=lambda x: int(x.split("_")[-1]))

    if len(fs_cols) >= 32:
        chosen = fs_cols[:32]
        print(f"      Found {len(fs_cols)} f_s_ columns – using first 32.")

    # Fallback to f_rest_ columns
    else:
        fr_cols = sorted([c for c in all_props if c.startswith("f_rest_")],
                         key=lambda x: int(x.split("_")[-1]))
        if len(fr_cols) >= 32:
            chosen = fr_cols[:32]
            print(f"      f_s_ not found. Using {len(fr_cols)} f_rest_ columns.")
        else:
            sys.exit(
                f"[ERROR] Neither f_s_ (found {len(fs_cols)}) nor f_rest_ "
                f"(found {len(fr_cols)}) have 32+ columns.\n"
                f"        Available properties: {all_props}"
            )

    features = np.column_stack(
        [vertex[col].astype(np.float32) for col in chosen]
    )
    print(f"      Feature matrix shape: {features.shape}")
    return features


# Step 3 – Cluster features into objects

def _run_dbscan(X: np.ndarray) -> np.ndarray:
    """Run DBSCAN clustering and return object IDs."""
    db = DBSCAN(eps=DBSCAN_EPS, min_samples=DBSCAN_MIN_SAMPLES, n_jobs=-1)
    return db.fit_predict(X).astype(np.int32)


def cluster_features(features: np.ndarray) -> np.ndarray:
    """
    Group similar features into clusters → returns object_id for each point.

    Strategy
    ────────
    Small clouds (≤50,000 points): run DBSCAN on everything.
    Large clouds (>50,000 points): run DBSCAN on a sample, then use KNN
                                   to label the remaining points.
    Points labeled -1 are noise/background.
    """
    n = features.shape[0]
    rng = np.random.default_rng(RANDOM_SEED)

    # Normalize features so distance is fair across dimensions
    normed = normalize(features, norm="l2")

    if n <= SAMPLE_THRESHOLD:
        # Process all points with DBSCAN
        print(f"[3/4] Running DBSCAN on all {n:,} points "
              f"(eps={DBSCAN_EPS}, min_samples={DBSCAN_MIN_SAMPLES}) …")
        labels = _run_dbscan(normed)

    else:
        # Large cloud: sample → DBSCAN → KNN propagation
        print(f"[3/4] Large cloud detected ({n:,} pts > {SAMPLE_THRESHOLD:,}).")
        print(f"      Sampling {SAMPLE_SIZE:,} points for DBSCAN …")

        idx_sample = rng.choice(n, size=SAMPLE_SIZE, replace=False)
        idx_rest   = np.setdiff1d(np.arange(n), idx_sample)

        X_sample = normed[idx_sample]
        X_rest   = normed[idx_rest]

        sample_labels = _run_dbscan(X_sample)

        n_clusters = len(set(sample_labels) - {NOISE_LABEL})
        n_noise    = (sample_labels == NOISE_LABEL).sum()
        print(f"      DBSCAN found {n_clusters} clusters, {n_noise:,} noise points in sample.")

        # Train KNN on labeled (non-noise) sample points only
        mask_labelled = sample_labels != NOISE_LABEL

        if mask_labelled.sum() == 0:
            print("      [WARN] DBSCAN found no clusters in sample (all noise).")
            print("      Try reducing eps or min_samples.")
            print("      Assigning object_id = -1 to all points.")
            return np.full(n, NOISE_LABEL, dtype=np.int32)

        print(f"      Training KNN (k={KNN_NEIGHBORS}) on "
              f"{mask_labelled.sum():,} labeled points …")
        knn = KNeighborsClassifier(n_neighbors=KNN_NEIGHBORS, n_jobs=-1)
        knn.fit(X_sample[mask_labelled], sample_labels[mask_labelled])

        print(f"      Predicting labels for {len(idx_rest):,} remaining points …")
        rest_labels = knn.predict(X_rest).astype(np.int32)

        # Combine sample and remaining labels in original order
        labels = np.empty(n, dtype=np.int32)
        labels[idx_sample] = sample_labels
        labels[idx_rest]   = rest_labels

    # Print summary
    unique_ids, counts = np.unique(labels, return_counts=True)
    n_obj   = (unique_ids != NOISE_LABEL).sum()
    n_noise = int(counts[unique_ids == NOISE_LABEL].sum()) if NOISE_LABEL in unique_ids else 0

    print(f"      Result: {n_obj} object clusters  |  {n_noise:,} noise points (id=-1)")
    if n_obj > 0:
        obj_counts = counts[unique_ids != NOISE_LABEL]
        print(f"      Cluster sizes – min: {obj_counts.min():,}  "
              f"max: {obj_counts.max():,}  "
              f"mean: {obj_counts.mean():.0f}")

    return labels


# Step 4 – Save the PLY with object IDs

def save_ply_with_object_ids(ply: PlyData, labels: np.ndarray,
                             out_path: str) -> None:
    """
    Add object_id column to every vertex and save as a new PLY file.
    """
    vertex = ply["vertex"]
    n      = len(vertex)

    print(f"[4/4] Building output PLY ({n:,} vertices + object_id) …")

    # Create new column structure with object_id added
    orig_dtype = [(p.name, vertex[p.name].dtype) for p in vertex.properties]
    new_dtype  = orig_dtype + [("object_id", np.int32)]

    out_array = np.empty(n, dtype=new_dtype)
    for p in vertex.properties:
        out_array[p.name] = vertex[p.name]
    out_array["object_id"] = labels

    new_vertex = PlyElement.describe(out_array, "vertex")

    # Keep any other elements (faces, edges, etc.)
    other = [e for e in ply.elements if e.name != "vertex"]
    ply_out = PlyData([new_vertex] + other, text=False)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    ply_out.write(out_path)

    size_mb = os.path.getsize(out_path) / 1_048_576
    print(f"      Saved  →  {out_path}  ({size_mb:.1f} MB)")


# Main entry point

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Add object_id clustering to a PLY point cloud."
    )
    p.add_argument(
        "--input",
        required=True,
        help="Path to source point_cloud.ply"
    )
    p.add_argument(
        "--output",
        required=True,
        help="Path to save the output PLY with object_id column"
    )
    p.add_argument(
        "--eps",
        default=DBSCAN_EPS,
        type=float,
        help=f"DBSCAN eps parameter (default: {DBSCAN_EPS})"
    )
    p.add_argument(
        "--min-samples",
        default=DBSCAN_MIN_SAMPLES,
        type=int,
        help=f"DBSCAN min_samples parameter (default: {DBSCAN_MIN_SAMPLES})"
    )
    p.add_argument(
        "--no-normalize",
        action="store_true",
        help="Skip L2 normalization before clustering"
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # Allow command line to override defaults
    global DBSCAN_EPS, DBSCAN_MIN_SAMPLES
    DBSCAN_EPS         = args.eps
    DBSCAN_MIN_SAMPLES = args.min_samples

    print("=" * 62)
    print("  Semantic 3DGS – Brain Transplant (prepare_scene.py)")
    print("=" * 62)

    ply      = load_ply(args.input)
    features = extract_semantic_features(ply)
    labels   = cluster_features(features)
    save_ply_with_object_ids(ply, labels, args.output)

    print("=" * 62)
    print("  Done ✓   object_id column added to all vertices.")
    print("=" * 62)


if __name__ == "__main__":
    main()