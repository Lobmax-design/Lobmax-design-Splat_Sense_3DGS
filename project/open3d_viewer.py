import sys
import os
import threading
import numpy as np
import open3d as o3d
from open3d.visualization import gui, rendering


DEFAULT_PLY = "point_cloud.ply"


def make_color(i):
    # simple color palette
    palette = [
        [0.8, 0.1, 0.1],
        [0.1, 0.6, 0.8],
        [0.2, 0.8, 0.3],
        [0.9, 0.6, 0.1],
        [0.7, 0.2, 0.9],
        [0.9, 0.3, 0.5],
        [0.3, 0.9, 0.9],
        [0.6, 0.6, 0.9],
    ]
    return palette[i % len(palette)]


class Open3DViewerApp:
    def __init__(self, ply_path=DEFAULT_PLY):
        self.ply_path = ply_path
        self.app = gui.Application.instance
        self.window = None
        self.scene = None
        self.cluster_names = []
        self.cluster_nodes = {}
        self.cluster_pcds = {}           # name -> o3d.geometry.PointCloud (original points)
        self.cluster_orig_points = {}    # name -> numpy array of original points
        self.cluster_transform = {}      # name -> dict with translate/rotate/scale
        self.selected_cluster = None

    def load_and_process(self):
        pcd = o3d.io.read_point_cloud(self.ply_path)
        if pcd.is_empty():
            raise RuntimeError("Point cloud is empty or could not be read")

        # Remove obvious outliers
        pcd, ind = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)

        # Downsample a little for performance (optional)
        # increase voxel size slightly for large clouds so the object remains visible
        pcd = pcd.voxel_down_sample(voxel_size=0.005)

        # Estimate normals (needed for reconstruction)
        pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.01, max_nn=30))

        # Cluster with DBSCAN (Open3D implementation)
        # DBSCAN clustering parameters — made more permissive to capture central object
        labels = np.array(pcd.cluster_dbscan(eps=0.03, min_points=50, print_progress=False))
        max_label = int(labels.max()) if labels.size else -1
        clusters = {}
        for i in range(max_label + 1):
            idx = np.where(labels == i)[0]
            if idx.size == 0:
                continue
            clusters[i] = idx

        # If clustering failed (many negatives), fall back to whole cloud
        if len(clusters) == 0:
            clusters[0] = np.arange(len(pcd.points))

        return pcd, clusters

    def build_ui(self):
        w = self.window
        self.main_panel = gui.Vert(0)
        # Clear stored clusters
        self.cluster_pcds.clear()
        self.cluster_orig_points.clear()
        self.cluster_transform.clear()

        self.status_label = gui.Label("Ready")
        self.main_panel.add_child(self.status_label)

        btn_reload = gui.Button("Reload and Process")
        btn_reload.horizontal_padding_em = 0
        btn_reload.vertical_padding_em = 0
        btn_reload.set_on_clicked(self.on_reload)
        self.main_panel.add_child(btn_reload)

        self.cluster_panel = gui.Vert(0, gui.Margins(6, 6, 6, 6))
        self.main_panel.add_child(gui.Label("Clusters:"))
        self.main_panel.add_child(self.cluster_panel)

        btn_reconstruct = gui.Button("Reconstruct Selected")
        btn_reconstruct.set_on_clicked(self.on_reconstruct)
        self.main_panel.add_child(btn_reconstruct)

        # Transform controls for selected cluster
        self.trans_x = gui.Slider(gui.Slider.DOUBLE)
        self.trans_x.set_limits(-5.0, 5.0)
        self.trans_x.set_on_value_changed(lambda v: self._on_transform_changed('tx', v))
        self.main_panel.add_child(gui.Label("Translate X"))
        self.main_panel.add_child(self.trans_x)

        self.trans_y = gui.Slider(gui.Slider.DOUBLE)
        self.trans_y.set_limits(-5.0, 5.0)
        self.trans_y.set_on_value_changed(lambda v: self._on_transform_changed('ty', v))
        self.main_panel.add_child(gui.Label("Translate Y"))
        self.main_panel.add_child(self.trans_y)

        self.trans_z = gui.Slider(gui.Slider.DOUBLE)
        self.trans_z.set_limits(-5.0, 5.0)
        self.trans_z.set_on_value_changed(lambda v: self._on_transform_changed('tz', v))
        self.main_panel.add_child(gui.Label("Translate Z"))
        self.main_panel.add_child(self.trans_z)

        self.scale_slider = gui.Slider(gui.Slider.DOUBLE)
        self.scale_slider.set_limits(0.1, 5.0)
        try:
            self.scale_slider.double_value = 1.0
        except Exception:
            pass
        self.scale_slider.set_on_value_changed(lambda v: self._on_transform_changed('s', v))
        self.main_panel.add_child(gui.Label("Scale"))
        self.main_panel.add_child(self.scale_slider)

        # Build scene widget
        self.scene = gui.SceneWidget()
        self.scene.scene = rendering.Open3DScene(self.window.renderer)

        # Container widget — we'll position children manually in on_layout
        container = gui.Widget()
        container.add_child(self.main_panel)
        container.add_child(self.scene)

        return container

    def _on_layout(self, layout_context):
        # Position the side panel at fixed width and scene fills the rest
        r = self.window.content_rect
        sidebar_w = 280
        # main_panel on left
        self.main_panel.frame = gui.Rect(r.x, r.y, sidebar_w, r.height)
        # scene fills remaining area
        self.scene.frame = gui.Rect(r.x + sidebar_w, r.y, max(0, r.width - sidebar_w), r.height)

    def on_reload(self):
        self.status_label.text = "Processing..."
        threading.Thread(target=self._reload_background, daemon=True).start()

    def _reload_background(self):
        try:
            pcd, clusters = self.load_and_process()
            # Update UI on main thread
            self.app.post_to_main_thread(self.window, lambda: self._display_clusters(pcd, clusters))
        except Exception as e:
            # post a readable error message to the label
            msg = f"Error: {e}"
            print(msg)
            self.app.post_to_main_thread(self.window, lambda: setattr(self.status_label, 'text', msg))

    def _display_clusters(self, pcd, clusters):
        try:
            self.scene.scene.clear_geometry()
        except Exception:
            pass
        try:
            self.cluster_panel.clear_children()
        except Exception:
            pass
        self.cluster_names = []
        self.cluster_nodes = {}
        # clear stored cluster data
        self.cluster_pcds.clear()
        self.cluster_orig_points.clear()
        self.cluster_transform.clear()

        # Add each cluster as separate geometry
        for i, idx in clusters.items():
            name = f"cluster_{i}"
            pts = np.asarray(pcd.points)[idx]
            cluster_pcd = o3d.geometry.PointCloud()
            cluster_pcd.points = o3d.utility.Vector3dVector(pts)
            color = make_color(i)
            cluster_pcd.paint_uniform_color(color)
            mat = rendering.MaterialRecord()
            mat.shader = "defaultUnlit"
            try:
                self.scene.scene.add_geometry(name, cluster_pcd, mat)
            except Exception as ex:
                print(f"Failed to add geometry {name}: {ex}")
                continue
            self.cluster_names.append(name)
            self.cluster_nodes[name] = True

            # store original points and pcd for transforms
            self.cluster_pcds[name] = cluster_pcd
            self.cluster_orig_points[name] = pts.copy()

            # Add checkbox + select button to panel
            row = gui.Vert()
            cb = gui.Checkbox(f"{name} ({len(pts)} pts)")
            cb.checked = True
            cb.set_on_checked(self._make_toggle_callback(name))
            sel_btn = gui.Button("Select")
            sel_btn.set_on_clicked(self._make_select_callback(name))
            row.add_child(cb)
            row.add_child(sel_btn)
            self.cluster_panel.add_child(row)

        # Fit camera; if bounding box looks wrong, fallback to largest cluster
        try:
            bbox = self.scene.scene.bounding_box
            # If bbox is degenerate or empty, compute fallback
            if bbox is None or np.any(np.isnan(bbox.get_extent())) or np.linalg.norm(bbox.get_extent()) < 1e-6:
                raise RuntimeError('degenerate bbox')
            self.scene.setup_camera(60, bbox, bbox.get_center())
            self.status_label.text = f"Loaded {len(pcd.points)} pts / {len(self.cluster_names)} clusters"
            print('Camera bbox center:', bbox.get_center(), 'extent:', bbox.get_extent())
        except Exception:
            # fallback: render largest cluster and set camera to it
            if len(self.cluster_names) > 0:
                # find largest by stored orig points
                largest = max(self.cluster_names, key=lambda n: self.cluster_orig_points.get(n).shape[0])
                try:
                    pcd_largest = self.cluster_pcds[largest]
                    fb_name = f"fallback_{largest}"
                    mat = rendering.MaterialRecord(); mat.shader = 'defaultUnlit'
                    try:
                        self.scene.scene.remove_geometry(fb_name)
                    except Exception:
                        pass
                    self.scene.scene.add_geometry(fb_name, pcd_largest, mat)
                    bbox2 = pcd_largest.get_axis_aligned_bounding_box()
                    self.scene.setup_camera(60, bbox2, bbox2.get_center())
                    self.status_label.text = f"Loaded {len(pcd.points)} pts / showing largest cluster {largest}"
                    print('Fallback camera to largest cluster', largest, 'center:', bbox2.get_center(), 'extent:', bbox2.get_extent())
                except Exception as ex:
                    print('Fallback camera error:', ex)
                    self.scene.setup_camera(60, o3d.geometry.AxisAlignedBoundingBox(min_bound=(-1,-1,-1), max_bound=(1,1,1)), np.array([0,0,0]))
            else:
                # fallback default
                self.scene.setup_camera(60, o3d.geometry.AxisAlignedBoundingBox(min_bound=(-1,-1,-1), max_bound=(1,1,1)), np.array([0,0,0]))
                self.status_label.text = f"Loaded {len(pcd.points)} pts / no clusters"

    def _make_toggle_callback(self, name):
        def cb(checked):
            if checked:
                try:
                    self.scene.scene.show_geometry(name)
                except Exception:
                    pass
            else:
                try:
                    self.scene.scene.hide_geometry(name)
                except Exception:
                    pass

        return cb

    def _make_select_callback(self, name):
        def on_click():
            self._select_cluster(name)
        return on_click

    def _select_cluster(self, name):
        # mark selection and update UI sliders
        self.selected_cluster = name
        t = self.cluster_transform.get(name, {'tx':0,'ty':0,'tz':0,'s':1.0})
        try:
            try:
                self.trans_x.double_value = float(t['tx'])
            except Exception:
                pass
            try:
                self.trans_y.double_value = float(t['ty'])
            except Exception:
                pass
            try:
                self.trans_z.double_value = float(t['tz'])
            except Exception:
                pass
            try:
                self.scale_slider.double_value = float(t.get('s', 1.0))
            except Exception:
                pass
        except Exception:
            pass
        self.status_label.text = f"Selected: {name}"

    def _on_transform_changed(self, key, value):
        if self.selected_cluster is None:
            return
        # update transform entry
        t = self.cluster_transform.setdefault(self.selected_cluster, {'tx':0,'ty':0,'tz':0,'s':1.0})
        t[key] = value
        # apply transform to points
        orig = self.cluster_orig_points[self.selected_cluster]
        # apply scale
        s = t.get('s',1.0)
        pts = orig * s
        # apply translation
        tx = t.get('tx',0.0); ty = t.get('ty',0.0); tz = t.get('tz',0.0)
        pts = pts + np.array([tx, ty, tz])
        # update geometry in scene
        pcd_new = o3d.geometry.PointCloud()
        pcd_new.points = o3d.utility.Vector3dVector(pts)
        # keep same color as original
        try:
            orig_pcd = self.cluster_pcds[self.selected_cluster]
            cols = np.asarray(orig_pcd.colors)
            if cols.shape[0] == 0:
                color = make_color(int(self.selected_cluster.split('_')[-1]))
                pcd_new.paint_uniform_color(color)
            else:
                pcd_new.colors = o3d.utility.Vector3dVector(cols)
        except Exception:
            pass
        # replace geometry
        try:
            self.scene.scene.remove_geometry(self.selected_cluster)
        except Exception:
            pass
        mat = rendering.MaterialRecord(); mat.shader = 'defaultUnlit'
        self.scene.scene.add_geometry(self.selected_cluster, pcd_new, mat)
        # update stored pcd to new transformed for future interactions
        self.cluster_pcds[self.selected_cluster] = pcd_new

    def on_reconstruct(self):
        # find checked cluster(s)
        selected = []
        for i in range(self.cluster_panel.child_count):
            child = self.cluster_panel.get_child(i)
            if isinstance(child, gui.Checkbox) and child.checked:
                selected.append(child.title)

        if len(selected) == 0:
            self.status_label.text = "No cluster selected for reconstruction"
            return

        self.status_label.text = "Reconstructing... (this may take a while)"
        threading.Thread(target=self._reconstruct_background, args=(selected,), daemon=True).start()

    def _reconstruct_background(self, selected_names):
        try:
            # For simplicity, reconstruct only the first selected cluster
            name = selected_names[0]
            geom = self.scene.scene.get_geometry(name)
            if geom is None:
                self.app.post_to_main_thread(self.window, lambda: self.status_label.set_text("Geometry not found"))
                return
                return

            # Extract points from geometry
            pcd_all = o3d.io.read_point_cloud(self.ply_path)
            pcd_all.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.01, max_nn=30))
            labels = np.array(pcd_all.cluster_dbscan(eps=0.02, min_points=100, print_progress=False))
            cluster_idx = int(name.split('_')[-1])
            idx = np.where(labels == cluster_idx)[0]
            cluster_pcd = pcd_all.select_by_index(idx)

            # Reconstruct mesh with Poisson
            mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(cluster_pcd, depth=9)
            densities = np.asarray(densities)
            density_thresh = np.quantile(densities, 0.02)
            vertices_to_remove = densities < density_thresh
            mesh.remove_vertices_by_mask(vertices_to_remove)

            mesh.compute_vertex_normals()

            mat = rendering.MaterialRecord()
            mat.shader = "defaultLit"
            mat.base_color = (1.0, 0.2, 0.2, 1.0)

            mesh_name = f"mesh_{cluster_idx}"
            self.app.post_to_main_thread(self.window, lambda: self.scene.scene.add_geometry(mesh_name, mesh, mat))
            self.app.post_to_main_thread(self.window, lambda: self.status_label.set_text("Reconstruction complete"))
        except Exception as e:
            self.window.post_to_main_thread(self.window, lambda: self.status_label.set_text(f"Error: {e}"))

    def run(self):
        self.app.initialize()
        self.window = gui.Application.instance.create_window("Open3D SuperSplat Viewer", 1400, 900)
        layout = self.build_ui()
        self.window.add_child(layout)
        # Set layout callback to position children
        self.window.set_on_layout(self._on_layout)
        # Start initial load
        self.on_reload()
        self.app.run()


def main():
    ply = DEFAULT_PLY
    if len(sys.argv) > 1:
        ply = sys.argv[1]
    if not os.path.exists(ply):
        print(f"PLY file not found: {ply}")
        return
    viewer = Open3DViewerApp(ply)
    viewer.run()


if __name__ == "__main__":
    main()
