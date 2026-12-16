"""nims.api: everything a module (block, view, reader, writer) needs from the framework, in one place.

    from nims.api import processor, param, to_dict, warn, SignalData

Modules (nims/modules/, and modules outside this project) and the code they share (nims/modlib/) import the
framework only from here; windows import their parts from nims.api.gui. This file needs no Qt, so a block can
run without a GUI (For each workers, scripts).

Stability: names here are never renamed or removed, only added. When framework files move, only the import
lines below change. Code in nims/framework itself may change freely.
"""
from __future__ import annotations

# --- registering blocks, views, file formats, data types ----------------------------------------------------
from nims.framework.core.registry import group_color, group_letter, parse_group_port, processor, reader, view, viewer
from nims.framework.core.view_blocks import view_block
from nims.framework.io.writer_registry import after_saved, final_path, writer
from nims.framework.datatype import register_data_type, DATA_TYPES

# --- parameters (the block's settings) ---------------------------------------------------------------------
from nims.framework.core.params import Pick, from_dict, param, parse_id_list, result_dict, split_list, to_dict
from nims.framework.core.params import describe as describe_params
from nims.framework.core.pickers import channel_options, channel_pick, label_options, labels_pick

# --- warnings, progress / Stop, results drawn in the block's window, caches, parallel work ------------------
from nims.framework.core.warnings import warn
from nims.framework.core.run_control import check_cancel, progress
from nims.framework.core.warnings import collect as collect_warnings
from nims.framework.core.block_plot import attach_plot, plot_of
from nims.framework.core.caches import on_clear_cache
from nims.framework.core.code_approval import register_builtin as register_builtin_code
from nims.framework.core.workers import thread_map
from nims.framework.core.workers import POOL as compute_pool

# --- data types and their helpers --------------------------------------------------------------------------
from nims.framework.datatype import (ChannelData, ClusterData, DataObject, EpochedData, EpochTfrData, EventData,
                                     SignalData, SpectrogramData, SpectrumData, SpikeData, TableData,
                                     MICROVOLT, TO_MICROVOLT, format_duration, microvolt_factor, not_microvolt,
                                     power_unit, to_jsonable)
from nims.framework.datatype.annotations import (NOT_NUMBERS, annotate, good_mask, good_rows, good_segments,
                                                 in_bad_intervals, in_intervals, nonfinite_samples,
                                                 merge_intervals)
from nims.framework.datatype.channel_map import MAPS, ChannelMap, Contact, auto_map, data_rows, row_grid, top_view
from nims.framework.datatype.channel_map import FLAT as MAP_FLAT, AXES as MAP_AXES
from nims.framework.datatype.channel_map import AUTO as MAP_AUTO, HEAD as MAP_HEAD, PROBE as MAP_PROBE
from nims.framework.datatype.channel_map import from_recording as map_from_recording
# names from before channel maps (kept for modules written against them)
LAYOUTS, ProbeLayout, auto_layout, PROBE_AUTO = MAPS, ChannelMap, auto_map, MAP_AUTO

# --- large recordings: samples left in the file (nims/framework/datatype/lazy.py) ---------------------------
from nims.framework.datatype.lazy import ComputedArray, FileArray, LazyArray, has_lazy, materialize, open_file
from nims.framework.core.memory_guard import NotEnoughMemory, require as require_memory
from nims.framework.core.memory_guard import FIXES as MEMORY_FIXES, format_bytes, signal_bytes, usable as usable_memory


def warn_not_microvolt(x, block: str, what: str, channels=None):
    """One warning when a block whose settings are in µV (`what`, e.g. "the thresholds") gets channels in another
    unit: the numbers are then taken in that unit."""
    other = not_microvolt(x, channels)
    if other:
        shown = ", ".join(f"{c} ({x.unit_of(c)})" for c in other[:6]) + (" …" if len(other) > 6 else "")
        warn(f"{block}: {what} are in µV, but channel(s) {shown} are not: the numbers are taken in their unit")


__all__ = [
    "processor", "reader", "view", "viewer", "view_block", "writer", "register_data_type", "DATA_TYPES",
    "group_color", "group_letter", "parse_group_port",
    "after_saved", "final_path",
    "Pick", "from_dict", "param", "parse_id_list", "result_dict", "split_list", "to_dict", "describe_params",
    "channel_options", "channel_pick", "label_options", "labels_pick",
    "warn", "collect_warnings", "progress", "check_cancel", "attach_plot", "plot_of", "on_clear_cache", "thread_map", "compute_pool",
    "register_builtin_code",
    "ChannelData", "ClusterData", "DataObject", "EpochedData", "EpochTfrData", "EventData", "SignalData",
    "MICROVOLT", "TO_MICROVOLT", "power_unit", "not_microvolt", "warn_not_microvolt", "microvolt_factor",
    "SpectrogramData", "SpectrumData", "SpikeData", "TableData", "format_duration", "to_jsonable",
    "annotate", "good_mask", "good_rows", "good_segments", "in_bad_intervals", "in_intervals", "nonfinite_samples", "NOT_NUMBERS", "merge_intervals",
    "MAPS", "ChannelMap", "Contact", "auto_map", "data_rows", "row_grid", "top_view", "MAP_AUTO", "MAP_HEAD",
    "MAP_PROBE", "MAP_FLAT", "MAP_AXES", "map_from_recording",
    "LAYOUTS", "ProbeLayout", "auto_layout", "PROBE_AUTO",
    "FileArray", "LazyArray", "ComputedArray", "has_lazy", "materialize", "open_file", "NotEnoughMemory",
    "require_memory", "MEMORY_FIXES", "format_bytes", "usable_memory", "signal_bytes",
]
