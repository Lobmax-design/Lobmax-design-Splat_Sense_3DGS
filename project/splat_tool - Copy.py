import sys
import os
from PySide6.QtWidgets import QApplication, QMainWindow
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtCore import QUrl

class SuperSplatDesktop(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SuperSplat Desktop - Object Aware")
        self.setGeometry(100, 100, 1600, 900)

        self.browser = QWebEngineView()
        self.setCentralWidget(self.browser)

        base_path = os.path.abspath("supersplat/dist/index.html")
        url = QUrl.fromLocalFile(base_path)
        url.setQuery("load=models/point_cloud_with_objects.ply")

        self.browser.load(url)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = SuperSplatDesktop()
    window.show()
    sys.exit(app.exec())