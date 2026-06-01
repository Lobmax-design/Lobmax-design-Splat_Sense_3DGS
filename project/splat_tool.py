import numpy as np
import sys
from vispy import app, gloo
from plyfile import PlyData
from PySide6.QtWidgets import QApplication, QMainWindow, QWidget, QHBoxLayout

# =========================
# SHADERS
# =========================

VERT_SHADER = """
attribute vec3 position;
attribute float size;
attribute vec3 color;
attribute float opacity;

uniform mat4 mvp;

varying vec3 v_color;
varying float v_opacity;

void main() {
    gl_Position = mvp * vec4(position,1.0);
    gl_PointSize = size;
    v_color = color;
    v_opacity = opacity;
}
"""

FRAG_SHADER = """
varying vec3 v_color;
varying float v_opacity;

void main() {
    vec2 c = gl_PointCoord - vec2(0.5);
    float r2 = dot(c,c);
    float g = exp(-r2 * 12.0);

    if (g < 0.02)
        discard;

    gl_FragColor = vec4(v_color, g * v_opacity);
}
"""

# =========================
# CANVAS
# =========================

class GaussianCanvas(app.Canvas):

    def __init__(self):
        super().__init__(keys='interactive', size=(1200,800))
        self.program = gloo.Program(VERT_SHADER, FRAG_SHADER)
        gloo.set_state(blend=True, depth_test=True)

        self.theta = 45
        self.phi = 20
        self.distance = 5.0
        self.last_pos = None

        self.radius = 1.0

    def set_data(self, pos, scale, color, opacity):

        # Compute bounding box
        center = pos.mean(axis=0)
        pos = pos - center

        bbox_min = pos.min(axis=0)
        bbox_max = pos.max(axis=0)
        self.radius = np.linalg.norm(bbox_max - bbox_min) / 2

        self.distance = self.radius * 2.5

        self.pos = pos
        self.scale = scale
        self.color = color
        self.opacity = opacity

        # Normalize point size relative to scene scale
        size = (scale[:,0] / scale[:,0].max()) * (self.radius * 20)

        self.program['position'] = pos.astype(np.float32)
        self.program['size'] = size.astype(np.float32)
        self.program['color'] = color.astype(np.float32)
        self.program['opacity'] = opacity.astype(np.float32)

        self.update()

    def on_mouse_press(self, event):
        self.last_pos = event.pos

    def on_mouse_move(self, event):
        if event.is_dragging and self.last_pos is not None:
            dx = event.pos[0] - self.last_pos[0]
            dy = event.pos[1] - self.last_pos[1]
            self.theta += dx * 0.5
            self.phi += dy * 0.5
            self.update()
            self.last_pos = event.pos

    def on_mouse_wheel(self, event):
        self.distance *= (1 - event.delta[1]*0.1)
        self.update()

    def on_draw(self, event):
        gloo.clear('black')

        projection = self.perspective(45, self.size[0]/self.size[1], 0.1, 1000)
        view = self.look_at()

        mvp = projection @ view
        self.program['mvp'] = mvp.astype(np.float32)

        self.program.draw('points')

    def perspective(self, fovy, aspect, znear, zfar):
        f = 1.0 / np.tan(np.radians(fovy)/2)
        return np.array([
            [f/aspect,0,0,0],
            [0,f,0,0],
            [0,0,(zfar+znear)/(znear-zfar),-1],
            [0,0,(2*zfar*znear)/(znear-zfar),0]
        ],dtype=np.float32)

    def look_at(self):
        eye = np.array([
            self.distance*np.cos(np.radians(self.phi))*np.sin(np.radians(self.theta)),
            self.distance*np.sin(np.radians(self.phi)),
            self.distance*np.cos(np.radians(self.phi))*np.cos(np.radians(self.theta))
        ])

        target = np.array([0,0,0])
        up = np.array([0,1,0])

        f = target-eye
        f /= np.linalg.norm(f)
        s = np.cross(f,up)
        s /= np.linalg.norm(s)
        u = np.cross(s,f)

        M = np.eye(4,dtype=np.float32)
        M[0,:3]=s
        M[1,:3]=u
        M[2,:3]=-f
        M[0,3]=-np.dot(s,eye)
        M[1,3]=-np.dot(u,eye)
        M[2,3]=np.dot(f,eye)
        return M

# =========================
# MAIN WINDOW
# =========================

class Viewer(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Educational Gaussian Viewer")
        self.setGeometry(100,100,1600,900)

        widget = QWidget()
        layout = QHBoxLayout(widget)
        self.setCentralWidget(widget)

        self.canvas = GaussianCanvas()
        layout.addWidget(self.canvas.native)

        self.load_ply()

    def load_ply(self):
        ply = PlyData.read("point_cloud.ply")
        v = ply['vertex']

        pos = np.stack((v['x'],v['y'],v['z']),axis=-1)
        scale = np.stack((v['scale_0'],v['scale_1'],v['scale_2']),axis=-1)
        color = np.stack((
            np.clip(0.5+0.282*v['f_dc_0'],0,1),
            np.clip(0.5+0.282*v['f_dc_1'],0,1),
            np.clip(0.5+0.282*v['f_dc_2'],0,1)
        ),axis=-1)
        opacity = 1/(1+np.exp(-v['opacity']))

        self.canvas.set_data(pos,scale,color,opacity)

# =========================

if __name__ == "__main__":
    qt_app = QApplication(sys.argv)
    window = Viewer()
    window.show()
    sys.exit(qt_app.exec())