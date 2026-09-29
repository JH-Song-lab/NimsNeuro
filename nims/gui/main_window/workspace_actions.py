"""Workspace section: new / open / save / save as / pack / unpack."""
from __future__ import annotations

import os

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from nims.graph import model as M
from nims.graph.package import PKG_EXT, pack, unpack
from nims.graph.serialize import WS_EXT, Workspace

from .common import APP_NAME


class WorkspaceActions:
    def new_workspace(self):
        if self._guard() and self._confirm_discard():
            self._set_workspace(Workspace())

    def open_workspace(self, path: str | None = None):
        if not self._guard() or not self._confirm_discard():
            return
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "Open workspace", "", f"NIMS workspace (*{WS_EXT})")
            if not path:
                return
        try:
            self._set_workspace(Workspace.load(path))
        except Exception as e:
            QMessageBox.critical(self, APP_NAME, f"Could not open workspace:\n{e}")
            return
        self.probe_data_blocks()
        missing = [n for n in self.ws.graph.iter_all() if n.state == M.MISSING]
        if missing:
            self.log(f"{len(missing)} linked file(s) missing: " + ", ".join(n.title for n in missing))

    def probe_data_blocks(self):
        """Read metadata (not samples) of data blocks saved without a summary, so they show it."""
        n = 0
        for node in self.ws.graph.iter_all():
            if (isinstance(node, M.DataNode) and not node.cached_summary and node.data is None
                    and node.state != M.MISSING and os.path.exists(node.path)):
                node.probe()
                n += 1
        if n:
            self.dirty = False  # reading metadata is not an edit
            self._update_title()
            self.log(f"read metadata of {n} data block(s)")

    def save_workspace(self) -> bool:
        if not self.ws.path:
            return self.save_workspace_as()
        try:
            self.ws.save()
        except Exception as e:
            QMessageBox.critical(self, APP_NAME, f"Could not save workspace:\n{e}")
            return False
        self.dirty = False
        self._update_title()
        self.log(f"saved workspace {self.ws.path}")
        return True

    def save_workspace_as(self) -> bool:
        path, _ = QFileDialog.getSaveFileName(self, "Save workspace", self.ws.path or f"workspace{WS_EXT}",
                                              f"NIMS workspace (*{WS_EXT})")
        if not path:
            return False
        if not path.endswith(WS_EXT):
            path += WS_EXT
        self.ws.path = path
        return self.save_workspace()

    def pack_workspace(self):
        if not self._guard():
            return
        ram_only = [n for n in self.ws.graph.iter_all()
                    if isinstance(n, M.SinkNode) and n.mode == M.SinkNode.RAM and n.result is not None]
        if ram_only:
            r = QMessageBox.question(
                self, APP_NAME, f"{len(ram_only)} RAM block(s) hold results that are not files and will not be "
                "packaged (they can be recomputed from the pipeline).\n\nContinue?")
            if r != QMessageBox.Yes:
                return
        default = os.path.splitext(self.ws.path)[0] + PKG_EXT if self.ws.path else f"workspace{PKG_EXT}"
        path, _ = QFileDialog.getSaveFileName(self, "Pack workspace", default, f"NIMS package (*{PKG_EXT})")
        if not path:
            return
        if not path.endswith(PKG_EXT):
            path += PKG_EXT
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            info = pack(self.ws, path, log=self.log)
        except Exception as e:
            QMessageBox.critical(self, APP_NAME, f"Packing failed:\n{e}")
            return
        finally:
            QApplication.restoreOverrideCursor()
        note = f"\n\nNot yet produced (will be generated when run): {len(info['missing'])}" if info["missing"] else ""
        QMessageBox.information(self, APP_NAME, f"Packed {info['files']} file(s) into\n{path}{note}")

    def unpack_package(self):
        if not self._guard() or not self._confirm_discard():
            return
        pkg, _ = QFileDialog.getOpenFileName(self, "Unpack package", "", f"NIMS package (*{PKG_EXT})")
        if not pkg:
            return
        default = os.path.splitext(pkg)[0]
        dest = QFileDialog.getExistingDirectory(self, "Extract into folder", os.path.dirname(default))
        if not dest:
            return
        dest = os.path.join(dest, os.path.basename(default))
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            ws_path = unpack(pkg, dest)
        except Exception as e:
            QMessageBox.critical(self, APP_NAME, f"Unpacking failed:\n{e}")
            return
        finally:
            QApplication.restoreOverrideCursor()
        self.dirty = False
        self.open_workspace(ws_path)
