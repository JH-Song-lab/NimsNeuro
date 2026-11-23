"""Workspace section: new / open / save / save as / pack / unpack.

A workspace is saved as a project folder (nims/framework/graph/project.py): Save as creates the folder, Open takes
the folder or the .nimsws inside it."""
from __future__ import annotations

import os
import shutil

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from nims.framework.core import user_modules
from nims.framework.graph import model as M
from nims.framework.graph import examples, project
from nims.framework.graph.package import PKG_EXT, pack, unpack
from nims.framework.graph.serialize import WS_EXT, Workspace

from ..dialogs.project_dialog import ProjectSaveDialog, open_workspace_dialog
from .common import APP_NAME


class WorkspaceActions:
    def new_workspace(self):
        if self._guard() and self._confirm_discard():
            self._use_project_modules(None)
            self._set_workspace(Workspace())

    def open_example(self, key: str):
        """Help ▸ Examples: a ready-wired workspace on a made-up recording, opened as a new untitled workspace."""
        if not self._guard() or not self._confirm_discard():
            return
        try:
            ws = examples.build(key)
        except Exception as e:
            QMessageBox.critical(self, APP_NAME, f"Could not open the example:\n{e}")
            return
        self._use_project_modules(None)
        self._set_workspace(ws)
        title = next(e.title for e in examples.EXAMPLES if e.key == key)
        self.log(f"opened the example '{title}' — read its notes; Save as… keeps it")

    def open_workspace(self, path: str | None = None):
        if not self._guard() or not self._confirm_discard():
            return
        if not path:
            path = open_workspace_dialog(self)
            if not path:
                return
        found = project.find_workspace(path)   # a project folder → its .nimsws
        if found is None:
            QMessageBox.critical(self, APP_NAME, f"No NIMS workspace ({WS_EXT}) in\n{path}")
            return
        path = found
        self._use_project_modules(path)   # before reading the workspace: its blocks must be known to keep settings
        try:
            self._set_workspace(Workspace.load(path))
        except Exception as e:
            QMessageBox.critical(self, APP_NAME, f"Could not open workspace:\n{e}")
            self._use_project_modules(self.ws.path)   # the workspace still open keeps its project's modules
            return
        self.probe_data_blocks()
        missing = [n for n in self.ws.graph.iter_all() if n.state == M.MISSING]
        if missing:
            self.log(f"{len(missing)} linked file(s) missing: " + ", ".join(n.title for n in missing))
        dropped = self.ws.graph.all_dropped_links()
        if dropped:
            self.log(f"removed {len(dropped)} link(s) from outputs that no longer exist: " + "; ".join(dropped))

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
        self._discard_autosave()
        self._update_title()
        self.log(f"saved workspace {self.ws.path}")
        return True

    def save_workspace_as(self) -> bool:
        """Create a new project folder (numbered when the name is taken) and save the workspace in it."""
        name = os.path.splitext(os.path.basename(self.ws.path))[0] if self.ws.path else "workspace"
        location = os.path.dirname(project.project_dir(self.ws.path)) if self.ws.path else None
        dlg = ProjectSaveDialog(self, name, location)
        if not dlg.exec():
            return False
        try:
            path = project.create(*dlg.values())
        except Exception as e:
            QMessageBox.critical(self, APP_NAME, f"Could not create the project folder:\n{e}")
            return False
        old = self.ws.path
        self.ws.path = path
        if self.save_workspace():
            self._copy_project_modules(path)
            return True
        self.ws.path = old
        return False

    def _copy_project_modules(self, ws_path: str):
        """Save as made a new project folder: take the open project's modules along, so it opens with its blocks."""
        src, dst = user_modules.project_dir(), project.modules_dir(ws_path)
        if not src or not os.path.isdir(src) or os.path.exists(dst):
            return
        try:
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"))
        except OSError as e:
            self.log(f"could not copy the project's modules folder to {dst}: {e}")
            return
        user_modules.relocate_project(dst)
        self.log(f"copied the project's modules folder to {dst}")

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
        dest = os.path.join(dest, project.free_folder_name(dest, os.path.basename(default)))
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
