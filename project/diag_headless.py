import sys
import traceback
import os
print('cwd:', os.getcwd())
fn = 'point_cloud.ply'
print('point_cloud.ply exists:', os.path.exists(fn))
try:
    import open3d as o3d
    import numpy as np
    print('open3d version:', o3d.__version__)
    pcd = o3d.io.read_point_cloud(fn)
    pts = np.asarray(pcd.points)
    print('points loaded:', pts.shape)
    ds = pcd.voxel_down_sample(voxel_size=0.005)
    dpts = np.asarray(ds.points)
    print('downsampled:', dpts.shape)
    labels = np.array(ds.cluster_dbscan(eps=0.03, min_points=50, print_progress=False))
    if labels.size == 0:
        print('dbscan produced no labels (empty)')
    else:
        unique = np.unique(labels)
        nclusters = int(unique.max() + 1)
        print('clusters found:', nclusters)
        # print first 10 cluster sizes
        from collections import Counter
        cnt = Counter(labels.tolist())
        print('sample cluster sizes:', dict(list(cnt.items())[:10]))
except Exception:
    traceback.print_exc()
    sys.exit(2)
