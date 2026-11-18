"""Sticky note on the canvas: free text, not part of the pipeline.

Notes live in `Graph.notes` (not in `Graph.nodes`), so the engine, fingerprints and live windows
never see them. They are saved with the workspace and with pipeline templates (notes inside a group).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .nodes.base import new_id

NOTE_COLORS = ("yellow", "blue", "green", "pink", "grey")
DEFAULT_SIZE = (200.0, 120.0)


@dataclass
class Note:
    text: str = ""
    pos: tuple = (0.0, 0.0)
    size: tuple = DEFAULT_SIZE
    color: str = "yellow"
    id: str = field(default_factory=new_id)

    def to_dict(self) -> dict:
        return {"id": self.id, "text": self.text, "pos": list(self.pos), "size": list(self.size),
                "color": self.color}

    @classmethod
    def from_dict(cls, d: dict) -> "Note":
        color = d.get("color", "yellow")
        return cls(text=str(d.get("text", "")), pos=tuple(d.get("pos", (0.0, 0.0))),
                   size=tuple(d.get("size", DEFAULT_SIZE)),
                   color=color if color in NOTE_COLORS else "yellow", id=d.get("id") or new_id())
