"""Entry point: python -m nims [workspace.nimsws | project folder]"""
import sys

from PySide6.QtCore import QCoreApplication, Qt
from PySide6.QtWidgets import QApplication

from nims import __version__
from nims.framework.core.registry import load_plugins
from nims.framework.core.workers import exit_now


def main():
    # On Windows Qt may default to ANGLE (GL ES); the Signal view's Spatial 3D tab needs desktop GL (set before QApplication).
    QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_UseDesktopOpenGL, True)
    app = QApplication(sys.argv)
    app.setApplicationName("NIMS Neuro")
    app.setApplicationVersion(__version__)
    try:  # the GUI's colours assume a light theme: don't follow a dark Windows / macOS theme (Qt >= 6.8)
        app.styleHints().setColorScheme(Qt.ColorScheme.Light)
    except AttributeError:
        pass
    load_plugins()
    from nims.framework.gui.main_window import MainWindow
    from nims.framework.gui.views import load_views
    load_views()
    win = MainWindow()
    win.show()
    # a NIMS that did not close normally left a recovery copy: offer it first
    if not win.offer_recovery() and len(sys.argv) > 1:
        win.open_workspace(sys.argv[1])
    win.check_updates_at_start()
    code = app.exec()
    if win.still_computing:
        exit_now(code)
    sys.exit(code)


if __name__ == "__main__":
    main()
