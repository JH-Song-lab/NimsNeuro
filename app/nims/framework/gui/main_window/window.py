"""Main window shell: canvas + toolbar + log; behaviour comes from one mixin per toolbar section."""
from __future__ import annotations

import os

from PySide6.QtCore import QPointF, Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import QApplication, QCheckBox, QDockWidget, QMainWindow, QMessageBox, QPlainTextEdit

from nims.framework.core import garbage, memory_guard, user_modules
from nims.framework.graph import disk_cache, memory
from nims.framework.graph import model as M
from nims.framework.graph import project
from nims.framework.graph.serialize import Workspace

from ..canvas.scene import GraphScene
from ..canvas.view import GraphView
from .. import project_context
from ..dialogs.sink_dialog import disk_mode_notice
from ..settings import app_settings
from ..live_controller import LiveController
from ..widgets.live_status import LiveStatus

from .common import APP_NAME, APP_TITLE, _snap
from .toolbar import ToolbarMixin
from .workspace_actions import WorkspaceActions
from .block_actions import BlockActions
from .pipeline_actions import PipelineActions
from .run_actions import RunActions
from .visualize_actions import VisualizeActions
from .context_menus import ContextMenus
from .note_actions import NoteActions
from .undo import UndoActions
from .foreach_actions import ForEachActions
from .autosave_actions import AutosaveActions
from .clipboard_actions import ClipboardActions
from .arrange_actions import ArrangeActions
from .update_actions import UpdateActions
from .run_thread import GraphBridge, RunThread

CLOSE_WAIT_MS = 30_000    # closing waits this long for a step that cannot be stopped midway (e.g. a file being written)


class MainWindow(ToolbarMixin, WorkspaceActions, BlockActions, ClipboardActions, ArrangeActions, PipelineActions,
                 ForEachActions, RunActions, VisualizeActions, ContextMenus, NoteActions, UndoActions, AutosaveActions,
                 UpdateActions, QMainWindow):
    def __init__(self):
        super().__init__()
        from nims.framework.core.registry import load_plugins
        from ..views import load_views
        load_plugins()
        load_views()   # view block widgets + every block window
        self.resize(1600, 900)
        self.ws = Workspace()
        self.stack: list[M.Graph] = []
        self.dirty = False
        self.busy = False
        self.runner: RunThread | None = None
        self.still_computing = False    # closed while a step that cannot be stopped still ran (nims/__main__.py)
        self._run_ids: set[str] | None = set()   # blocks the running Run computes (None: all)

        # unused objects are freed in this thread only (never in a worker: see garbage.py)
        garbage.keep_to_this_thread()
        self._garbage_timer = QTimer(self)
        self._garbage_timer.timeout.connect(garbage.step)
        self._garbage_timer.start(1000)

        self.bridge = GraphBridge()
        self.bridge.event.connect(self._on_graph_event)
        # live windows (block windows / temporary views); its cache is shared with Run
        self.live = LiveController(log=lambda m: None, parent=self)
        self.live.can_fill = lambda: not self.busy  # a Run fills RAM/Save blocks itself
        self.scene = GraphScene(self)
        self.view = GraphView(self.scene, self)
        self.setCentralWidget(self.view)
        self.view.leave_group.clicked.connect(lambda: self.exit_group())

        self.scene.nodeDoubleClicked.connect(self.on_double_click)
        self.view.selectionMenuRequested.connect(self.on_selection_menu)
        self.scene.contextMenuRequested.connect(self.on_context_menu)
        self.scene.linkDroppedOnEmpty.connect(self.on_link_dropped_on_empty)
        self.scene.filesDropped.connect(self.on_files_dropped)
        self.scene.deleteRequested.connect(self.delete_selected)
        self.scene.frameAction.connect(self.on_frame_action)
        self.scene.message.connect(lambda m: self.statusBar().showMessage(m, 5000))
        self.scene.moved.connect(self._mark_dirty)
        self._setup_undo()
        self.scene.moved.connect(self._schedule_step)  # moves / resizes / view mode: one undo step

        self._build_log()
        self._log_module_messages()   # modules of the module library that could not be loaded
        self.live.message.connect(self.log)
        self.live.message.connect(lambda _m: self._mark_dirty())  # a filled Save block wrote its file
        self.scene.nudgeRequested.connect(self.nudge_selected)
        self.scene.fitRequested.connect(self.fit_selection)
        self._setup_clipboard_actions()
        self._setup_arrange_actions()
        self._setup_updates()
        self._build_toolbar()
        self.live_status = LiveStatus(self.live, self)
        self.statusBar().addPermanentWidget(self.live_status)
        self.statusBar().showMessage("Load data (toolbar or drag files onto the canvas) to start.")
        self._setup_autosave()
        self._set_workspace(Workspace())
        # figures / channel maps from block windows and views go to this workspace's project folder
        project_context.set_source(lambda: self.ws.path, lambda: self.save_workspace_as() and self.ws.path)
        # RAM results kept on disk go to this workspace's project folder (cache), %TEMP% while unsaved
        disk_cache.set_workspace_source(lambda: self.ws.path if self.ws is not None else None)
        project_context.set_recordings(self._recordings)   # channel map editor ▸ From recording…
        disk_cache.root()            # files left by an app that did not close normally are deleted now
        self._ram_warned: set[str] = set()

    def _act(self, text, icon, slot, shortcut=None, tip=None):
        a = QAction(icon, text, self)
        a.triggered.connect(slot)
        if shortcut:
            a.setShortcut(QKeySequence(shortcut))
        a.setToolTip(f"{tip or text}" + (f"  ({shortcut})" if shortcut else ""))
        self.addAction(a)
        return a

    def _build_log(self):
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(5000)
        self.log_dock = QDockWidget("Log", self)
        self.log_dock.setWidget(self.log_view)
        self.addDockWidget(Qt.BottomDockWidgetArea, self.log_dock)
        self.log_dock.hide()

    def log(self, text: str):
        self.log_view.appendPlainText(text)
        self.statusBar().showMessage(text, 4000)

    def _log_module_messages(self):
        """Write what loading module files reported; a problem opens the log so it is seen."""
        msgs = user_modules.take_messages()
        for _problem, text in msgs:
            self.log(text)
        if any(problem for problem, _ in msgs):
            self.log_dock.show()

    def _use_project_modules(self, ws_path: str | None, shipped: bool = False):
        """Load the modules folder of the project of `ws_path` (none: drop the previous project's modules). Module
        files not approved on this PC are shown and asked about first (an example shipped with the app: its own
        code, approved without asking)."""
        folder = project.modules_dir(ws_path)
        user_modules.load_project(folder)
        files = user_modules.waiting()
        if files:
            if shipped:
                user_modules.approve_files(files, "example shipped with the app")
            elif not self.ask_module_approval(folder, files):
                files = []
            if files:
                user_modules.take_messages()       # the load again reports what still matters
                user_modules.load_project(folder)
        self._log_module_messages()

    def ask_module_approval(self, folder: str, files: list[str]) -> bool:
        """Show the code of the module files and ask; True when the user approved them (and they are approved)."""
        from ..dialogs.module_approval_dialog import ModuleApprovalDialog
        dlg = ModuleApprovalDialog(folder, files, self)
        if not dlg.exec():
            return False
        dlg.approve()
        return True

    @property
    def graph(self) -> M.Graph:
        return self.stack[-1]

    def _set_workspace(self, ws: Workspace):
        if self.ws:
            self._drop_disk_results(self.ws.graph)
        if self.ws and self.bridge in self.ws.graph.listeners:
            self.ws.graph.listeners.remove(self.bridge)
        self.ws = ws
        ws.graph.listeners.append(self.bridge)
        self.live.set_root(ws.graph)
        self.stack = [ws.graph]
        self.scene.set_graph(ws.graph)
        self.dirty = False
        self._discard_autosave()  # the previous workspace was saved or its changes discarded
        self._reset_history()
        self._update_title()
        self.view.fit_all()

    def _update_title(self):
        example = getattr(self.ws, "example", None)
        name = (os.path.basename(self.ws.path) if self.ws.path
                else f"Example: {example} (locked — Save as… keeps a copy)" if example else "untitled")
        self.setWindowTitle(f"{name}{' *' if self.dirty else ''} — {APP_TITLE}")
        names = ["Workspace"] + [g.parent.title for g in self.stack[1:]]
        self.crumb.setText("  ▸  ".join(names))
        inside = len(self.stack) > 1
        self.a_up.setEnabled(inside)
        self.view.leave_group.show_for(names[-1] if inside else None, names[-2] if inside else "")

    def _mark_dirty(self):
        if not self.dirty:
            self.dirty = True
            self._update_title()

    def _on_graph_event(self, event: str, kw: dict):
        self.scene.on_graph_event(event, kw)
        self.live.on_graph_event(event, kw)
        self._history_event(event, kw)
        if event == "node_removed" and not getattr(self.history, "restoring", False):
            self.check_sweeps_soon()
        if event == "node_removed":   # deleted for good (not moved into a group): its files on disk go
            QTimer.singleShot(0, lambda n=kw["node"]: n.graph is None and self._drop_disk_results(n))
        if event == "ram_too_big":
            self._ram_too_big(kw["node"])
        if event in ("node_added", "node_removed", "link_added", "link_removed", "node_changed",
                     "note_added", "note_removed", "note_changed"):
            self._mark_dirty()

    def _recordings(self) -> list:
        """[(title, load)] of the workspace's data blocks with a signal (load() reads it: channels, electrodes,
        channel names)."""
        out = []
        for n in self.ws.graph.iter_all():
            if isinstance(n, M.DataNode) and not isinstance(n, M.CurrentFileNode) and n.kind in (None, "signal"):
                def load(n=n):
                    x = n.data if n.data is not None else n.load()
                    return (list(x.channels), dict(getattr(x, "electrodes", None) or {}),
                            list(getattr(x, "channel_names", None) or []))
                out.append((n.title, load))
        return out

    # RAM results kept on disk (nims/framework/graph/disk_cache.py) --------------------------------------------
    @staticmethod
    def _drop_disk_results(where):
        """Delete the files on disk (RAM results kept on disk, disk input copies) of a graph or a (deleted) block,
        groups included."""
        nodes = list(where.iter_all()) if isinstance(where, M.Graph) else \
            [where] + (list(where.inner.iter_all()) if getattr(where, "inner", None) is not None else [])
        for n in nodes:
            if isinstance(n, (M.SinkNode, M.ProcessorNode)):
                n.deleted()

    def _ram_too_big(self, node):
        """A RAM block (Keep on disk off) holds a large result while memory runs short: offer Keep on disk (once
        per block; "Don't show this again" for every block)."""
        if node.id in self._ram_warned or node.graph is None or node.disk \
                or app_settings().value("cache/no_ram_warning", False, type=bool):
            return
        self._ram_warned.add(node.id)
        free = memory_guard.free_ram()
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Warning)
        box.setWindowTitle(APP_NAME)
        box.setText(f"“{node.title}” holds {memory.format_bytes(memory.estimate_bytes(node.result))} in memory, and "
                    f"this computer is running short of memory"
                    + (f" ({memory.format_bytes(free)} free)." if free is not None else "."))
        box.setInformativeText("Keep on disk writes this RAM block's result to the project's cache folder, where it "
                               "takes almost no memory. It is written again whenever something above the block "
                               "changes, which wears an SSD when done very often; the files are deleted when the "
                               "app closes.")
        keep = box.addButton("Keep on disk", QMessageBox.AcceptRole)
        box.addButton("Not now", QMessageBox.RejectRole)
        never = QCheckBox("Don't show this again")
        box.setCheckBox(never)
        box.exec()
        if never.isChecked():
            app_settings().setValue("cache/no_ram_warning", True)
        if box.clickedButton() is keep:
            disk_mode_notice(self)
            if self.busy:   # the run may still use the result: the next run keeps it on disk
                node.disk = True
                self.log(f"{node.title}: Keep on disk is on; the next run writes its result to disk")
            else:
                QApplication.setOverrideCursor(Qt.WaitCursor)
                try:
                    node.set_disk(True)
                    self.log(f"{node.title}: result moved to disk ({memory.format_bytes(node.disk_bytes)})")
                except Exception as ex:
                    node.disk = False
                    QMessageBox.warning(self, APP_NAME, f"Could not keep {node.title} on disk: {ex}")
                finally:
                    QApplication.restoreOverrideCursor()
            node.graph.emit("node_changed", node=node)

    def _confirm_discard(self) -> bool:
        if not self.dirty:
            return True
        r = QMessageBox.question(self, APP_NAME, "Save changes to the current workspace?",
                                 QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
        if r == QMessageBox.Save:
            return self.save_workspace()
        return r == QMessageBox.Discard

    def _guard(self) -> bool:
        if self.busy:
            self.statusBar().showMessage("Busy — wait for the run to finish (or Stop).", 4000)
            return False
        return True

    def closeEvent(self, e):
        if self.busy:
            self.stop_run()
            if self.runner:
                self.runner.wait(5000)
        if self._confirm_discard():
            self._stop_autosave()
            self.hide()     # closed for the user; what is still computed is stopped first
            runner = self.runner
            checked = self._stop_update_check()
            self.still_computing = not self.live.close(CLOSE_WAIT_MS) or not checked or (
                runner is not None and not runner.wait(CLOSE_WAIT_MS))
            self._drop_disk_results(self.ws.graph)
            disk_cache.remove_own()
            e.accept()
        else:
            e.ignore()

    def _new_pos(self, pos: QPointF | None, near: M.Node | None = None) -> tuple[float, float]:
        if pos is not None:
            return _snap(pos)
        if near is not None and near.id in self.scene.node_items:
            item = self.scene.node_items[near.id]
            r = item.sceneBoundingRect()
            return _snap(QPointF(r.right() + 80, item.pos().y()))
        return _snap(self.view.center_scene_pos())

    def _single_selected(self) -> M.Node | None:
        sel = self.scene.selected_nodes()
        return sel[0] if len(sel) == 1 else None

    def _select_all(self):
        for item in list(self.scene.node_items.values()) + list(self.scene.note_items.values()):
            item.setSelected(True)
