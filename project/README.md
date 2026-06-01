# Open3D SuperSplat-style Point Cloud Viewer

This small desktop application uses Open3D's GUI to load a PLY point cloud, denoise and cluster it, and allow selective reconstruction (Poisson) of clusters.

Files:

- `open3d_viewer.py` — main application. Run with `python open3d_viewer.py [point_cloud.ply]`.
- `requirements.txt` — Python dependencies.

Quick start:

1. Create a virtual environment (recommended):

```bash
python -m venv .venv
source .venv/Scripts/activate   # Windows: .venv\Scripts\activate
```

2. Install requirements:

```bash
pip install -r requirements.txt
```

3. Run the viewer (ensure `point_cloud.ply` is in the project folder or pass path):

```bash
python open3d_viewer.py point_cloud.ply
```

Notes and limitations:

- The app clusters the point cloud and lists clusters in a side panel. Toggle clusters to show/hide.
- Click `Reconstruct Selected` to run Poisson surface reconstruction for the selected cluster (may be slow for large clusters).
- This is a minimal starting point — we can enhance selection via mouse picking, add per-cluster materials, and add export/save features.
