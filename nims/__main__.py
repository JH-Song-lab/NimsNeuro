"""Entry point: python -m nims [workspace.nimsws]"""
import sys

from PySide6.QtCore import QCoreApplication, Qt
from PySide6.QtWidgets import QApplication

from nims.core.registry import load_plugins


def main():
    # On Windows Qt may default to ANGLE (GL ES); the 3D scope needs desktop GL (set before QApplication).
    QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_UseDesktopOpenGL, True)
    app = QApplication(sys.argv)
    app.setApplicationName("NIMS Neuro")
    load_plugins()
    from nims.gui.main_window import MainWindow
    from nims.gui.scopes import load_scopes
    load_scopes()
    win = MainWindow()
    win.show()
    if len(sys.argv) > 1:
        win.open_workspace(sys.argv[1])
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
