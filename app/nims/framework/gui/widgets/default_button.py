"""The "Default" button of a block's window and of its Parameters dialog: keep the settings shown as the default for
new blocks of that kind, or take a default (nims/framework/core/block_defaults.py)."""
from __future__ import annotations

from typing import Callable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMenu, QToolButton

from nims.framework.core import block_defaults


class DefaultButton(QToolButton):
    """name    the kind of block
    current()  its parameters as shown now, with what is still being typed (may raise ValueError)
    apply(p)   take these parameters
    say(text, error)   a short message to the user"""

    def __init__(self, name: str, current: Callable, apply: Callable, say: Callable, parent=None):
        super().__init__(parent)
        self.name, self._current, self._apply, self._say = name, current, apply, say
        self.setText("Default")
        self.setToolTip("Keep these settings as the default for new blocks of this kind, or load a default.\n"
                        "Channels, event labels, files and other choices that belong to one recording are left out.")
        self.setAutoRaise(True)
        self.setPopupMode(QToolButton.InstantPopup)
        self.setFocusPolicy(Qt.StrongFocus)      # a click ends the editing of a text or number box
        menu = QMenu(self)
        menu.setToolTipsVisible(True)
        self.set_action = menu.addAction("Set as default", self.set_default)
        self.set_action.setToolTip(f"New {name} blocks start with the settings shown here")
        menu.addSeparator()
        self.mine_action = menu.addAction("Load my default", self.load_mine)
        self.mine_action.setToolTip("Give this block the settings kept with Set as default")
        self.nims_action = menu.addAction("Load NIMS default", self.load_nims)
        self.nims_action.setToolTip("Give this block the original settings")
        menu.aboutToShow.connect(self.update_menu)
        self.setMenu(menu)

    def update_menu(self):
        try:
            mine = block_defaults.saved(self.name, type(self._current())) is not None
        except ValueError:
            mine = True
        self.mine_action.setEnabled(mine)

    def set_default(self):
        try:
            block_defaults.save(self.name, self._current())
        except (ValueError, OSError) as e:
            self._say(f"The default was not kept: {e}", True)
            return
        self._say(f"New {self.name} blocks now start with these settings", False)

    def load_mine(self):
        self._load(lambda p: block_defaults.with_saved(self.name, p), "Your default is loaded")

    def load_nims(self):
        self._load(block_defaults.with_builtin, "The NIMS default is loaded")

    def _load(self, make: Callable, text: str):
        try:
            new = make(self._current())
        except ValueError as e:
            self._say(str(e), True)
            return
        if new is not None:
            self._apply(new)
            self._say(text, False)
