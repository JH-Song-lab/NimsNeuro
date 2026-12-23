"""The user's default settings (Set as default): the file, and what a damaged or older one does."""
import dataclasses
import json
import os
from dataclasses import dataclass

from nims.framework.core import block_defaults as D
from nims.framework.core.params import Pick, describe, param


@dataclass
class _P:
    low: float = param(300.0, min=0.0, max=1000.0)
    order: int = param(4)
    kind: str = param("a", choices=["a", "b"])
    name: str = param("mine", recording=False)
    note: str = param("")                          # free text of a module that says nothing about it
    at: float = param(0.0, recording=True)
    channels: str = param("", pick=Pick("many"))
    level: str = param("auto", pick=Pick("auto_number"))
    marks: list = param([])


def write(d):
    with open(D.store_path(), "w", encoding="utf-8") as fh:
        fh.write(d if isinstance(d, str) else json.dumps(d))


def test_what_belongs_to_a_recording():
    assert [f.name for f in describe(_P) if f.recording] == ["note", "at", "channels", "marks"]


def test_save_load_and_back_to_the_nims_default():
    mine = _P(low=1.0, order=2, kind="b", name="x", level="3.5", note="n", at=9.0, channels="1, 2", marks=[1])
    D.save("One", mine)
    D.save("Two", _P(order=9))
    assert D.new_params("One", _P) == _P(low=1.0, order=2, kind="b", name="x", level="3.5")
    here = _P(low=5.0, note="mine", at=2.0, channels="7", marks=[3])
    assert D.with_saved("One", here) == dataclasses.replace(here, low=1.0, order=2, kind="b", name="x", level="3.5")
    assert D.with_builtin(mine) == _P(note="n", at=9.0, channels="1, 2", marks=[1])
    D.save("One", D.with_builtin(mine))            # the NIMS settings as default: no default of one's own
    assert D.saved("One", _P) is None and D.with_saved("One", here) is None and D.new_params("One", _P) == _P()
    assert D.new_params("Two", _P).order == 9      # the other block's default stays


def test_values_that_no_longer_fit_are_left_out():
    write({"One": {"low": 5000.0, "order": 2.5, "kind": "gone", "name": 3, "at": 7.0, "removed": 1, "level": "2"}})
    assert D.new_params("One", _P) == _P(level="2")
    write({"One": {"low": True, "order": 6, "kind": "b"}})
    assert D.new_params("One", _P) == _P(order=6, kind="b")


def test_a_damaged_or_missing_file_means_nims_defaults():
    for text in ("{ not json", "[1, 2]", '{"One": 3}'):
        write(text)
        assert D.new_params("One", _P) == _P()
    os.remove(D.store_path())
    assert D.new_params("One", _P) == _P()
    D.save("One", _P(order=1))
    assert D.new_params("One", _P).order == 1
    os.remove(D.store_path())
