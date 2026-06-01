import sys
import os
import time
import socket
import socketserver
import threading
import urllib.parse
import numpy as np
from typing import Tuple
from plyfile import PlyData, PlyElement
from http.server import SimpleHTTPRequestHandler, HTTPServer

# Set Chromium flags BEFORE importing Qt
# These flags prevent issues with local server communication
def _inject_chromium_flags() -> None:
    flags = [
        "--disable-web-security",
        "--allow-file-access-from-files",
        "--allow-running-insecure-content",
        "--no-sandbox",
        "--no-proxy-server",  # Prevents Windows from blocking localhost
        "--enable-features=SharedArrayBuffer",
        "--disable-background-timer-throttling",
        "--disable-renderer-backgrounding",
        "--disable-service-workers",  # Disables caching that causes stale pages
    ]
    for flag in flags:
        if flag not in sys.argv:
            sys.argv.append(flag)

    print("[server] Chromium flags injected:")
    for f in flags:
        print(f"         {f}")


_inject_chromium_flags()  # Must be before ANY PySide6 import

# Import Qt after Chromium flags are set
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QMainWindow,
    QMessageBox,
    QVBoxLayout,
    QWidget,
)
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWebEngineCore import (
    QWebEngineProfile,
    QWebEnginePage,
    QWebEngineSettings,
)
from PySide6.QtCore import QUrl, QTimer


# HTTP Server Configuration
SERVER_HOST = "127.0.0.1"
SERVER_PORT = 8766  # Unique port to avoid SW cache conflicts

_PROJECT_ROOT    = os.path.dirname(os.path.abspath(__file__))
_PLY_SERVER_PATH = "/supersplat/dist/models/point_cloud_with_objects.ply"

# Viewer URL with PLY file parameter
_VIEWER_URL = (
    f"http://{SERVER_HOST}:{SERVER_PORT}/supersplat/dist/index.html"
    f"?load={_PLY_SERVER_PATH}"
)

_DIST_DIR   = os.path.join(_PROJECT_ROOT, "supersplat", "dist")
_INDEX_HTML = os.path.join(_DIST_DIR, "index.html")

# Path to the PLY file that the viewer loads
_PLY_PATH = os.path.join(_DIST_DIR, "models", "point_cloud_with_objects.ply")


# Custom HTTP handler with CORS headers

class _CORSHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=_PROJECT_ROOT, **kwargs)

    def translate_path(self, path: str) -> str:
        clean_path = urllib.parse.urlparse(path).path
        return super().translate_path(clean_path)

    def end_headers(self) -> None:
        self.send_header("Cross-Origin-Opener-Policy",   "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Access-Control-Allow-Origin",  "*")
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
        self.send_header("Pragma",        "no-cache")
        self.send_header("Expires",       "0")
        super().end_headers()

    def log_message(self, fmt, *args) -> None:
        if args and len(args) >= 2 and str(args[1]).startswith(("4", "5")):
            print(f"[server] {fmt % args}")


# Allow socket reuse to prevent "Address already in use" on restart
socketserver.TCPServer.allow_reuse_address = True


class _ReuseAddrHTTPServer(HTTPServer):
    allow_reuse_address = True


def _start_server() -> _ReuseAddrHTTPServer:
    """Start the HTTP server on localhost."""
    server = _ReuseAddrHTTPServer((SERVER_HOST, SERVER_PORT), _CORSHandler)

    # Run on a daemon thread so it stops when Qt closes
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    # Wait for the server to be ready
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((SERVER_HOST, SERVER_PORT), timeout=0.1):
                break
        except OSError:
            time.sleep(0.05)
    else:
        print(f"[server] WARNING: port {SERVER_PORT} did not become ready within 3 s")

    print(f"[server] Listening on  http://{SERVER_HOST}:{SERVER_PORT}")
    print(f"[server] Serving root  {_PROJECT_ROOT}")
    return server


# Bridge between JavaScript console and Python for export/delete operations

class _ConsolePage(QWebEnginePage):

    _LEVEL = {
        QWebEnginePage.JavaScriptConsoleMessageLevel.InfoMessageLevel:    "INFO ",
        QWebEnginePage.JavaScriptConsoleMessageLevel.WarningMessageLevel: "WARN ",
        QWebEnginePage.JavaScriptConsoleMessageLevel.ErrorMessageLevel:   "ERROR",
    }

    # Path to the PLY file that the viewer displays
    PLY_SRC: str = _PLY_PATH

    def __init__(self, profile: QWebEngineProfile, browser: QWebEngineView):
        super().__init__(profile, browser)
        self._browser = browser  # Keep reference for dialogs and reloads

    # Print JavaScript console messages to Python console
    def javaScriptConsoleMessage(self, level, message, line_number, source_id):
        tag       = self._LEVEL.get(level, "LOG  ")
        short_src = os.path.basename(source_id) if source_id else "?"
        print(f"[JS:{tag}] {short_src}:{line_number}  {message}")

        # Handle export command from editor.ts
        if message.startswith("CMD:EXPORT:"):
            try:
                object_id = int(message.split(":")[-1])
            except ValueError:
                print(f"[bridge] ERROR: malformed EXPORT message: {message}")
                return
            self._handle_export(object_id)

        # Handle delete command from editor.ts
        elif message.startswith("CMD:DELETE:"):
            try:
                object_id = int(message.split(":")[-1])
            except ValueError:
                print(f"[bridge] ERROR: malformed DELETE message: {message}")
                return
            self._handle_delete(object_id)

    # Load PLY file into memory
    @staticmethod
    def _load_vertices(ply_path: str) -> Tuple[PlyData, np.ndarray]:
        """Load PLY file and return the vertex data array."""
        if not os.path.isfile(ply_path):
            raise FileNotFoundError(
                f"PLY not found: {ply_path}\n"
                f"Run prepare_scene.py to generate it."
            )

        ply_data = PlyData.read(ply_path)

        if "vertex" not in [el.name for el in ply_data.elements]:
            raise RuntimeError("PLY has no 'vertex' element.")

        vertex_data = ply_data["vertex"].data
        print(f"[bridge] Loaded {len(vertex_data):,} vertices from {ply_path}")

        if "object_id" not in vertex_data.dtype.names:
            raise RuntimeError(
                "PLY has no 'object_id' property.\n"
                "Run prepare_scene.py to embed object IDs."
            )

        return ply_data, vertex_data

    # Export selected object to a file
    def _handle_export(self, object_id: int) -> None:
        """Save all points with matching object_id to a new PLY file."""
        print(f"[bridge] EXPORT requested  →  object_id={object_id}")

        # Load the PLY file
        try:
            ply_data, vertex_data = self._load_vertices(self.PLY_SRC)
        except (FileNotFoundError, RuntimeError) as exc:
            QMessageBox.critical(self._browser, "Export failed", str(exc))
            print(f"[bridge] EXPORT ERROR: {exc}")
            return

        # Filter points by object_id
        mask             = vertex_data["object_id"] == object_id
        filtered_vertices = vertex_data[mask]

        if len(filtered_vertices) == 0:
            msg = f"No vertices found for object_id={object_id}."
            QMessageBox.warning(self._browser, "Export", msg)
            print(f"[bridge] EXPORT WARN: {msg}")
            return

        print(
            f"[bridge] EXPORT: {mask.sum():,} / {len(vertex_data):,} vertices "
            f"match object_id={object_id}"
        )

        # Ask user where to save the file
        default_name = f"object_{object_id}.ply"
        save_path, _ = QFileDialog.getSaveFileName(
            self._browser,
            f"Export Object {object_id}",
            os.path.join(_PROJECT_ROOT, default_name),
            "PLY Files (*.ply);;All Files (*)"
        )

        if not save_path:
            print("[bridge] EXPORT cancelled by user.")
            return

        # Write the filtered PLY
        try:
            out_element = PlyElement.describe(filtered_vertices, "vertex")
            PlyData([out_element], text=False).write(save_path)
            print(f"[bridge] EXPORT OK → {save_path}  ({len(filtered_vertices):,} vertices)")
            QMessageBox.information(
                self._browser,
                "Export complete",
                f"Object {object_id} exported.\n\n"
                f"Vertices: {len(filtered_vertices):,}\n"
                f"File: {save_path}"
            )
        except Exception as exc:
            QMessageBox.critical(self._browser, "Export failed", str(exc))
            print(f"[bridge] EXPORT ERROR writing file: {exc}")

    # Delete selected object from the PLY
    def _handle_delete(self, object_id: int) -> None:
        """Remove all points with matching object_id and update the PLY file."""
        print(f"[bridge] DELETE requested  →  object_id={object_id}")

        # Confirm with user
        reply = QMessageBox.question(
            self._browser,
            "Confirm Delete",
            f"Permanently delete all points for Object {object_id}?\n\n"
            f"This will overwrite:\n{self.PLY_SRC}\n\n"
            "This action cannot be undone.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if reply != QMessageBox.StandardButton.Yes:
            print("[bridge] DELETE cancelled by user.")
            return

        # Load the PLY file
        try:
            ply_data, vertex_data = self._load_vertices(self.PLY_SRC)
        except (FileNotFoundError, RuntimeError) as exc:
            QMessageBox.critical(self._browser, "Delete failed", str(exc))
            print(f"[bridge] DELETE ERROR: {exc}")
            return

        # Filter to remove the object (keep all others)
        mask               = vertex_data["object_id"] != object_id
        remaining_vertices = vertex_data[mask]
        removed_count      = len(vertex_data) - len(remaining_vertices)

        if removed_count == 0:
            msg = f"No vertices found for object_id={object_id}. Nothing deleted."
            QMessageBox.warning(self._browser, "Delete", msg)
            print(f"[bridge] DELETE WARN: {msg}")
            return

        print(
            f"[bridge] DELETE: removing {removed_count:,} vertices, "
            f"keeping {len(remaining_vertices):,}"
        )

        # Keep non-vertex elements (faces, edges, etc.)
        other_elements = [el for el in ply_data.elements if el.name != "vertex"]

        # Step 1: Release the file by loading a blank page
        print("[bridge] Loading about:blank to release file lock …")
        self._browser.load(QUrl("about:blank"))

        # Step 2: Write the updated PLY after a delay
        # (gives Windows time to release the file lock)
        ply_path    = self.PLY_SRC
        viewer_url  = QUrl(_VIEWER_URL)
        browser_ref = self._browser

        def _write_and_reload() -> None:
            try:
                out_element = PlyElement.describe(remaining_vertices, "vertex")

                # Overwrite the PLY file with remaining vertices
                with open(ply_path, "wb") as fh:
                    PlyData(
                        [out_element] + other_elements,
                        text=False
                    ).write(fh)

                print(
                    f"[bridge] DELETE OK → {ply_path} "
                    f"({len(remaining_vertices):,} vertices remain)"
                )

            except OSError as exc:
                print(f"[bridge] DELETE ERROR writing file: {exc}")
                QTimer.singleShot(
                    0,
                    lambda: QMessageBox.critical(
                        browser_ref,
                        "Delete failed",
                        f"Could not write PLY file:\n{exc}\n\n"
                        "Try closing any program that may have the file open."
                    )
                )
                return

            # Reload the viewer with the updated PLY
            print("[bridge] Reloading viewer with updated PLY …")
            browser_ref.load(viewer_url)

        # Wait 800 ms before writing to ensure file is fully released
        QTimer.singleShot(800, _write_and_reload)
        print("[bridge] Write + reload deferred by 800 ms.")


# Main application window

class SuperSplatDesktop(QMainWindow):

    PLY_SRC: str = _PLY_PATH

    def __init__(self):
        super().__init__()
        self.setWindowTitle("SuperSplat Desktop – Semantic Viewer")
        self.setGeometry(100, 100, 1600, 900)

        # Create an Off-The-Record (Incognito) profile
        # This prevents caching and Service Worker interference
        self._profile = QWebEngineProfile("", self)
        self._apply_profile_settings(self._profile)

        # Create the web view (must be before _ConsolePage)
        self.browser = QWebEngineView()

        # Create the custom page with export/delete support
        self._page = _ConsolePage(self._profile, self.browser)
        self.browser.setPage(self._page)

        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.browser)

        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)

        # Check that required files exist
        self._check_paths()

        # Load viewer after a short delay for GPU initialization
        QTimer.singleShot(200, self._load_viewer)

    def _load_viewer(self) -> None:
        print(f"[desktop_app] Loading : {_VIEWER_URL}")
        self.browser.load(QUrl(_VIEWER_URL))

    # Apply security and performance settings to the browser
    @staticmethod
    def _apply_profile_settings(profile: QWebEngineProfile) -> None:
        s = profile.settings()
        s.setAttribute(QWebEngineSettings.WebAttribute.LocalContentCanAccessFileUrls,   True)
        s.setAttribute(QWebEngineSettings.WebAttribute.LocalContentCanAccessRemoteUrls, True)
        s.setAttribute(QWebEngineSettings.WebAttribute.JavascriptEnabled,               True)
        s.setAttribute(QWebEngineSettings.WebAttribute.LocalStorageEnabled,             True)
        s.setAttribute(QWebEngineSettings.WebGLEnabled,                                 True)
        s.setAttribute(QWebEngineSettings.WebAttribute.Accelerated2dCanvasEnabled,      True)
        s.setAttribute(QWebEngineSettings.WebAttribute.ScrollAnimatorEnabled,           True)
        profile.setHttpCacheType(QWebEngineProfile.HttpCacheType.MemoryHttpCache)
        print("[desktop_app] QWebEngineProfile settings applied.")

    # Verify required files exist
    @staticmethod
    def _check_paths() -> None:
        print("\n[desktop_app] ── Pre-flight checks ──────────────────────────")
        ok = True

        if os.path.isfile(_INDEX_HTML):
            print(f"[desktop_app] ✓  index.html : {_INDEX_HTML}")
        else:
            ok = False
            print(f"[desktop_app] ✗  index.html MISSING")
            print(f"[desktop_app]    Fix : cd supersplat && npm run build")
            QMessageBox.critical(
                None, "Build missing",
                f"Viewer not built.\n\nRun:\n  cd supersplat\n  npm run build\n\n"
                f"Expected:\n{_INDEX_HTML}"
            )

        if os.path.isfile(_PLY_PATH):
            size_mb = os.path.getsize(_PLY_PATH) / 1_048_576
            print(f"[desktop_app] ✓  PLY file  : {_PLY_PATH}  ({size_mb:.1f} MB)")
        else:
            ok = False
            print(f"[desktop_app] ✗  PLY MISSING")
            print(f"[desktop_app]    Fix : python prepare_scene.py")

        print("[desktop_app] ✓  All paths OK.\n" if ok else
              "[desktop_app] ✗  Fix missing files.\n")
        print(f"[desktop_app] ── URL : {_VIEWER_URL}")
        print(f"[desktop_app] ────────────────────────────────────────────────\n")


# Start the app

if __name__ == "__main__":
    _server = _start_server()

    app = QApplication(sys.argv)
    window = SuperSplatDesktop()
    window.show()

    exit_code = app.exec()

    # Properly shut down the server and release the port
    _server.shutdown()
    _server.server_close()
    print("[server] Port 8766 released.")

    sys.exit(exit_code)