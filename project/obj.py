from PySide6.QtWidgets import QApplication
from PySide6.QtWebEngineWidgets import QWebEngineView
import sys

app = QApplication(sys.argv)
view = QWebEngineView()
view.setHtml("<h1>WebEngine Working</h1>")
view.show()
sys.exit(app.exec())
print("Done.")