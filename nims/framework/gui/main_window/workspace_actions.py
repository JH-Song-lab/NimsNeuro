"""Workspace section: new / open / save / save as / save as example / pack / unpack, and Help ▸ Examples.

Examples (nims/framework/graph/examples.py) are locked workspaces: opening one gives an untitled copy, so the
example itself only changes through Save as example… (which asks before replacing one).

A workspace is saved as a project folder (nims/framework/graph/project.py): Save as creates the folder, Open takes
the folder or the .nimsws inside it."""
from __future__ import annotations

import os
import shutil

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QFileDialog, QInputDialog, QMessageBox

from nims.framework.core import code_approval, user_modules
from nims.framework.graph import examples, memory, project
from nims.framework.graph import model as M
from nims.framework.graph.package import PKG_EXT, pack, unpack
from nims.framework.graph.serialize import WS_EXT, Workspace

from ..dialogs.project_dialog import ProjectSaveDialog, open_workspace_dialog
from .common import APP_NAME


def _shipped_example(path: str) -> bool:
    """The workspace file lies in the app's own examples folder (its real place, links followed)."""
    try:
        root = os.path.realpath(examples.examples_dir())
        return os.path.commonpath([os.path.normcase(os.path.realpath(path)), os.path.normcase(root)]) == \
            os.path.normcase(root)
    except ValueError:   # another drive
        return False


class WorkspaceActions:
    def note_unapproved(self, blocks, where: str):
        """Tell once (in the log and a box that does not block) that blocks hold code not approved on this PC."""
        waiting = code_approval.unapproved(blocks)
        if not waiting:
            return
        names = ", ".join(sorted({n.title for n in waiting}))
        text = (f"{where} has {len(waiting)} Python block(s) with code you have not approved on this PC ({names}). "
                f"They do not run until you open them (double-click), read the code and press 'Approve and run'.")
        self.log(text)
        box = QMessageBox(QMessageBox.Information, APP_NAME, text, QMessageBox.Ok, self)
        box.setModal(False)
        box.setAttribute(Qt.WA_DeleteOnClose)
        box.show()

    def new_workspace(self):
        if self._guard() and self._confirm_discard():
            self._use_project_modules(None)
            self._set_workspace(Workspace())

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
        # before reading the workspace: its blocks must be known to keep settings
        self._use_project_modules(path, shipped=_shipped_example(path))
        try:
            ws = Workspace.load(path)
            if ws.locked:   # an example: work on an untitled copy, the example stays as it is
                ws.example = os.path.basename(os.path.dirname(path))
                ws.path, ws.locked = None, False
            self._set_workspace(ws)
        except Exception as e:
            QMessageBox.critical(self, APP_NAME, f"Could not open workspace:\n{e}")
            self._use_project_modules(self.ws.path)   # the workspace still open keeps its project's modules
            return
        self.probe_data_blocks()
        blocks = list(self.ws.graph.iter_all())
        if getattr(self.ws, "example", None) and _shipped_example(path):
            code_approval.approve_all(blocks, "example shipped with the app")   # the app's own code
        else:
            self.note_unapproved(blocks, "This workspace")
        if getattr(self.ws, "example", None):
            self.log(f"opened the example '{self.ws.example}' as an untitled copy (the example is locked); "
                     "Save as… keeps your changes as a project of your own")
        missing = [n for n in self.ws.graph.iter_all() if n.state == M.MISSING]
        if missing:
            self.log(f"{len(missing)} linked file(s) missing: " + ", ".join(n.title for n in missing))
        dropped = self.ws.graph.all_dropped_links()
        if dropped:
            self.log(f"removed {len(dropped)} link(s) that could not be restored: " + "; ".join(dropped))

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
        name = (os.path.splitext(os.path.basename(self.ws.path))[0] if self.ws.path
                else getattr(self.ws, "example", None) or "workspace")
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

    def save_as_example(self):
        """Save the workspace as a locked example (the repository's examples folder, shipped with NIMS); the files
        it links are copied into the example. A taken name replaces that example after asking."""
        if not self._guard():
            return
        default = getattr(self.ws, "example", None) or (
            os.path.splitext(os.path.basename(self.ws.path))[0] if self.ws.path else "")
        while True:
            name, ok = QInputDialog.getText(self, "Save as example",
                                            "Example name (shown in Help ▸ Examples):", text=default)
            if not ok:
                return
            name = name.strip()
            err = project.name_error(name)
            if not err:
                break
            QMessageBox.warning(self, APP_NAME, err)
            default = name
        if examples.exists(name):
            r = QMessageBox.question(self, APP_NAME, f"The example '{name}' exists. Replace it with this workspace?",
                                     QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Cancel)
            if r != QMessageBox.Yes:
                return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            info = examples.save_as_example(self.ws, name, modules_dir=user_modules.project_dir())
        except Exception as e:
            QMessageBox.critical(self, APP_NAME, f"Could not save the example:\n{e}")
            return
        finally:
            QApplication.restoreOverrideCursor()
        size = f"; copied {info['files']} linked file(s), {memory.format_bytes(info['bytes'])}" if info["files"] else ""
        self.log(f"saved the example '{name}' (locked) to {info['path']}{size}")

    def fill_examples_menu(self, menu):
        """Help ▸ Examples: the examples folder's workspaces."""
        menu.clear()
        found = examples.list_examples()
        for name, path in found:
            menu.addAction(name, lambda _=False, p=path: self.open_workspace(p))
        if not found:
            menu.addAction("(no examples yet — Save ▾ ▸ Save as example… makes one)").setEnabled(False)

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
