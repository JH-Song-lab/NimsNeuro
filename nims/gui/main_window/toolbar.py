"""Toolbar layout: captioned sections Workspace | Blocks | Pipeline | Run | Visualize | View."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import QLabel, QMenu, QSizePolicy, QToolBar, QWidget

from nims.graph import model as M

from .. import icons
from ..widgets.tool_section import ToolSection, vline


class ToolbarMixin:
    def _sync_live_action(self, on: bool):
        if self.a_live.isChecked() != on:
            self.a_live.blockSignals(True)
            self.a_live.setChecked(on)
            self.a_live.blockSignals(False)

    def _build_toolbar(self):
        tb = QToolBar("Tools", self)
        tb.setMovable(False)
        tb.setStyleSheet("QToolBar { spacing: 0px; padding: 2px; }")
        self.addToolBar(Qt.TopToolBarArea, tb)
        self.toolbar = tb
        sections = []

        # Workspace ---------------------------------------------------------
        ws = ToolSection("Workspace")
        ws.add(self._act("New", icons.new_ws(), self.new_workspace, "Ctrl+N", "New workspace"))
        ws.add(self._act("Open", icons.open_ws(), self.open_workspace, "Ctrl+O", "Open workspace"))
        save_menu = QMenu(self)
        save_menu.addAction(self._act("Save as…", icons.save_ws(), self.save_workspace_as, "Ctrl+Shift+S"))
        ws.add(self._act("Save", icons.save_ws(), self.save_workspace, "Ctrl+S", "Save workspace"), save_menu)
        ws.add(self._act("Pack", icons.pack(), self.pack_workspace, None,
                         "Package the workspace with all linked files (.nimspkg)"))
        ws.add(self._act("Unpack", icons.unpack(), self.unpack_package, None, "Unpack a .nimspkg and open it"))
        sections.append(ws)

        # Edit (undo / redo) ---------------------------------------------------
        edit = ToolSection("Edit")
        self.a_undo = self._act("Undo", icons.undo(), self.undo, "Ctrl+Z", "Undo the last change")
        self.a_redo = self._act("Redo", icons.redo(), self.redo, "Ctrl+Y", "Redo (also Ctrl+Shift+Z)")
        self.a_redo.setShortcuts([QKeySequence("Ctrl+Y"), QKeySequence("Ctrl+Shift+Z")])
        edit.add(self.a_undo)
        edit.add(self.a_redo)
        self._update_undo_actions()
        sections.append(edit)

        # Blocks --------------------------------------------------------------
        nodes = ToolSection("Blocks")
        nodes.add(self._act("Load data", icons.load_data(), lambda: self.load_data_dialog(), "Ctrl+L",
                            "Load recording files as data blocks"))
        self.block_menus = {}
        for kind, text, icon, tip in (
                ("processor", "Processor", icons.processor(), "Add a processing block (connects after the selected block)"),
                ("viewer", "Viewer", icons.viewer(), "Add a viewer block: a live window on its inputs "
                                                    "(connects after the selected block)"),
                ("editor", "Editor", icons.data_editor(), "Add a data editor block: split / stitch / edit "
                                                               "channels and time (connects after the selected block)"),
                ("statistics", "Statistics", icons.statistics(), "Add a statistics block for result tables: summary, "
                                                                 "group comparisons, correlation, table tools")):
            action = QAction(icon, text, self)
            action.setToolTip(tip)
            menu = QMenu(self)
            menu.aboutToShow.connect(lambda m=menu, k=kind: self._fill_block_menu(m, lambda name: self.add_processor(name),
                                                                                  kind=k))
            self._fill_block_menu(menu, lambda name: self.add_processor(name), kind=kind)
            button = nodes.add(action, menu, instant=True)
            self.block_menus[kind] = menu
            if kind == "processor":
                self.proc_button = button
        nodes.add(self._act("RAM", icons.ram(), lambda: self.add_sink(M.SinkNode.RAM), None,
                            "Add a RAM result block (keeps the result in memory)"))
        nodes.add(self._act("Save", icons.save_block(), lambda: self.add_sink(M.SinkNode.SAVE), None,
                            "Add a Save result block (writes the result to a file)"))
        nodes.add(self._act("Note", icons.note(), lambda: self.add_note(), None,
                            "Add a sticky note to the canvas (double-click it to edit the text)"))
        sections.append(nodes)

        # Pipeline ------------------------------------------------------------
        pipe = ToolSection("Pipeline")
        pipe.add(self._act("Group", icons.group(), self.group_selected, "Ctrl+G",
                           "Group the selected blocks into a subsystem"))
        pipe.add(self._act("Ungroup", icons.ungroup(), self.ungroup_selected, "Ctrl+Shift+G"))
        pipe.add(self._act("For each", icons.foreach(), lambda: self.add_foreach(), "Ctrl+E",
                           "For each file: run the selected blocks once per recording, in parallel\n"
                           "(wraps the selection in a loop frame; with nothing selected, places an empty frame)"))
        self.a_up = self._act("Up", icons.up(), self.exit_group, "Alt+Up", "Leave the group")
        pipe.add(self.a_up)
        pipe.add(self._act("Save pipe", icons.template_save(), self.save_template_selected, None,
                           "Save the selected group as a pipeline template (.nimspipe)"))
        pipe.add(self._act("Load pipe", icons.template_load(), self.load_template_dialog, None,
                           "Place a pipeline template"))
        sections.append(pipe)

        # Run -----------------------------------------------------------------
        run = ToolSection("Run")
        self.a_run = self._act("Run all", icons.run(), self.run_all, "F5", "Run every result block")
        self.a_run_sel = self._act("Run sel.", icons.run_selected(), self.run_selected, "Shift+F5",
                                   "Run the selected result blocks / groups")
        self.a_step = self._act("Step", icons.step(), self.step_run, "F10",
                                "Run only the next result block that is not up to date")
        self.a_stop = self._act("Stop", icons.stop(), self.stop_run, None, "Stop after the current block")
        self.a_stop.setEnabled(False)
        self.a_clear = self._act("Clear", icons.clear(), self.clear_results, None,
                                 "Free memory: drop results held by RAM blocks (Save files stay)")
        for a in (self.a_run, self.a_run_sel, self.a_step, self.a_stop, self.a_clear):
            run.add(a)
        self.a_live = QAction(icons.live(), "Live", self)
        self.a_live.setCheckable(True)
        self.a_live.setChecked(self.live.live)
        self.a_live.setToolTip("Live mode: open viewers and scopes recompute whenever a parameter changes\n"
                               "(preview only — Run writes RAM / Save blocks)")
        self.a_live.toggled.connect(self.live.set_live)
        self.live.liveChanged.connect(self._sync_live_action)
        run.add(self.a_live)
        sections.append(run)

        # Visualize -----------------------------------------------------------
        viz = ToolSection("Visualize")
        a_scope = QAction(icons.scope(), "Scope", self)
        a_scope.setToolTip("Open a live scope on an output of the selected block (updates as parameters change)")
        self.scope_menu = QMenu(self)
        self.scope_menu.aboutToShow.connect(self._fill_scope_menu)
        viz.add(a_scope, self.scope_menu, instant=True)
        viz.add(self._act("Probe", icons.probe(), self.open_probe_editor, None,
                          "Probe layout editor: make or change electrode layouts (grid and µm positions)\n"
                          "and save them to this project or to your library"))
        sections.append(viz)

        # View ------------------------------------------------------------------
        view = ToolSection("View")
        view.add(self._act("Fit", icons.fit(), self.view.fit_all, "Ctrl+0", "Fit all blocks in view"))
        self.a_params = QAction(icons.params(), "Params", self)
        self.a_params.setCheckable(True)
        self.a_params.setChecked(self.scene.show_params)
        self.a_params.setToolTip("Show parameter editors on the blocks (type values directly)")
        self.a_params.toggled.connect(self.scene.set_show_params)
        view.add(self.a_params)
        log_act = self.log_dock.toggleViewAction()
        log_act.setText("Log")
        log_act.setIcon(icons.log())
        log_act.setShortcut(QKeySequence("Ctrl+`"))
        self.addAction(log_act)
        view.add(log_act)
        sections.append(view)

        for i, s in enumerate(sections):
            if i:
                tb.addWidget(vline())
            tb.addWidget(s)

        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        tb.addWidget(spacer)
        self.crumb = QLabel()
        self.crumb.setStyleSheet("color:#455a64; padding-right:12px; font-weight:bold;")
        tb.addWidget(self.crumb)

        # shortcut-only actions (also in context menus)
        self._act("Duplicate", icons.processor(), self.duplicate_selected, "Ctrl+D")
        self._act("Select all", icons.fit(), self._select_all, "Ctrl+A")
