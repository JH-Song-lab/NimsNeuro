# NimsNeuro
Universal signal processing tools for DGIST NIMS

## Run

```bash
python -m nims                 # empty workspace
python -m nims my.nimsws       # open a workspace
python tests/run_tests.py      # headless tests (or: python -m pytest tests)
python tests/run_tests.py test_formats   # only matching test files
python -m nims.io.convert rec.rhs rec.nwb  # batch format conversion
```

The legacy single-file app is still available as `python UItest.py`.

## Concepts

The workspace is a block diagram (Simulink style):

| Block | Meaning |
|---|---|
| **Data** (blue box) | A recording file. Only its metadata is read when placed; samples load when a block or viewer needs them. Double-click for the full header. |
| **Processor** (triangle) | One processing function. Parameters are edited directly on the block (or right-click → Parameters…). Processor → processor links run in sequence without storing anything. |
| **Data Editor** (violet) | Reshape / combine / clean data: stitch, dividers, downsample, artifact rejection. |
| **Viewer** (monitor) | A live window (double-click) that shows its inputs and also has outputs (e.g. Spike Viewer → spikes). |
| **RAM** (green) | Keeps the result in memory. |
| **Save** (orange) | Writes the result to a file in the chosen format (NWB recommended) and remembers the path. |
| **Group** | A sub-pipeline (select blocks → Group). Double-click to open it. Save it as a template (`.nimspipe`) to reuse the same steps and parameters. |

### Live mode, caching and scopes

- **Live** (Run section, on by default): every parameter edit recomputes what is downstream and updates all open viewer and scope windows. Live only previews; **Run** writes RAM/Save blocks.
- **Caching:** each block's result is keyed by a fingerprint (its parameters + everything upstream + file size/time). Changing one parameter recomputes only that block and what follows it. Going back to an earlier value is instant. RAM/Save blocks that already hold the result for the current pipeline are reused, even after reopening the workspace.
- **View-only settings** (e.g. a viewer's colour map or frequency range) are not part of the fingerprint. They never make downstream results out of date.
- **Scopes:** Scope (toolbar or right-click) works on any block output. Many windows can be open; all update live.

### Artifacts

Artifact marks (`bad_intervals` in absolute seconds, `bad_channels`) travel with the data. The data itself is never cut. Blocks respect the marks:

- PSD uses only clean segments.
- Spectrogram blanks bad frames.
- Spike detection/clustering skip marked spikes and channels.
- CAR/CMR leave bad channels out of the reference.

Marks come from **Artifact rejection (auto)**, **Artifact rejection (manual)** (scroll and mark in a window) and from stitching joins.

### Files

- `.nimsws` is the workspace: the graph, parameters and file paths only (relative paths when possible).
- `.nimspipe` is a pipeline template.
- `.nimspkg` is a zip of the workspace plus every file it links to, including companions such as `.dat` + `.json` (toolbar **Pack** / **Unpack**).

## Blocks

| Category | Block | Notes / legacy source |
|---|---|---|
| Basic | Select, Epoch (fixed) | |
| Filter | Highpass, Lowpass, Notch | causal `lfilter` by default, like the legacy app (`butter_*`, `notchFilter`); zero-phase option |
| Filter | Smooth, Re-reference (CAR / CMR) | `smoothFilter`, `carFilter`, `cmrFilter` |
| Filter | Bandpass | SOS, zero phase |
| Spectral | PSD (Welch), Spectrogram | `psd`, `spectrogram` |
| Spike | Spike Detect, Spike Cluster | `spikeDetect_*Threshold`, `pushButton_runClustering_pressed` |
| Data Editor | Stitch (time), Stitch (channels) | ports grow as files are connected; merged in port order; mismatches → warning or error |
| Data Editor | Channel divider, Time divider | one output per group/range; unconnected outputs are dropped; reorder / rename channels |
| Data Editor | Downsample | polyphase / decimate / pick every Nth |
| Data Editor | Artifact rejection (auto / manual) | amplitude, jump, flat-line detectors; manual marking window |
| Viewer | Spike Viewer | legacy "Spike analysis" tab: draggable thresholds, spike boxes, probe geometry, clustering |
| Viewer | Spectral Viewer | legacy "Frequency analysis" tab: PSD + band power + spectrogram |
| Viewer | Signal Viewer | legacy "All / Idv Channels" + "Spatial Signal" tabs, spike overlay, channel selection link |

Scopes: Traces, Channels, Spatial 3D, Spectrum, Spectrogram, Spike waveforms, Spike geometry, Clusters.

## File formats

- **Read:**
  - Intan RHS
  - Blackrock NSx
  - Spike2 SMR
  - TDT
  - CSV
  - NIMS `.npz`
  - NWB
  - MATLAB
  - binary `.dat` (+ `.json` / Kilosort `params.py`)
  - through MNE: EDF / BDF / GDF / BrainVision / FIF / EEGLAB / Neuroscan
  - through neo: Open Ephys, Neuralynx, Plexon, ABF, Intan RHD, SpikeGLX, …
- **Write** (Save block / Convert):
  - NWB (recommended, standard: electrodes, `invalid_times`, units)
  - NIMS `.npz`
  - MATLAB `.mat`
  - binary `.dat` (Kilosort / SpikeInterface)
  - CSV
  - EDF+
  - MNE FIF

Optional packages:
- `isosplit6` for the Isosplit clustering algorithm
- `PyOpenGL` for the Spatial 3D view
- `brpylib` / `tdt` (MNE / neo fallbacks exist)
- `sonpy` for `.smrx`

## Extending (one block / feature per file)

Create one file in the matching folder, e.g. `nims/processing/filter/gain.py` (or a `.py` file in a folder listed in the `NIMS_PLUGIN_PATH` environment variable). The palette, the on-block parameter editors, the parameter dialog and port type checking are all generated from the declaration:

```python
from dataclasses import dataclass
from nims.core import SignalData, param, processor

@dataclass
class GainParams:
    k: float = param(2.0, label="Gain", help="multiplier")

@processor("Gain", inputs={"in": SignalData}, outputs={"out": SignalData}, params=GainParams, category="Filter")
def gain(p: GainParams, **inputs) -> SignalData:
    """Multiply the signal by k."""
    x = inputs["in"]
    return x.derive(x.data * p.k, {"op": "Gain", "k": p.k})
```

- **Ports:**
  - `"in*"` gives a growing list of inputs.
  - `"name?"` is an optional input.
  - `outputs_fn=lambda p: {...}` gives outputs that depend on the parameters.
- **Warnings:** `nims.core.warnings.warn(msg)` shows a non-fatal warning on the block.
- **Viewer blocks:** `@viewer(...)` in `nims/viewers/`, with a `ViewerWindow` subclass registered with `@register_window` in `nims/gui/viewers/` (see `nims/gui/viewers/base.py`).
- **Readers / writers:** one file in `nims/io/readers/` (`@reader(..., probe=...)`) or `nims/io/writers/` (`@writer`).
- **Scopes:** one file in `nims/gui/scopes/` (`@register_scope`).
- **Data types:** one file in `nims/data/`.

## Layout

```
nims/
  core/            params, registry (@processor/@viewer/@reader), channels, warnings
  data/            base, channel_data, signal, epoched, spectrum, spectrogram, spikes, clusters, probe, annotations
  io/readers/      one file per format (+ metadata-only probes)
  io/writers/      one file per format
  io/convert.py    batch conversion
  processing/
    basic/         select, epoch_fixed
    filter/        bandpass, highpass, lowpass, notch, smooth, rereference
    spectral/      psd, spectrogram, band_power
    spike/         detect, threshold, cluster, pca, quality
    editor/        stitch_time, stitch_channels, channel_divider, time_divider, downsample, artifact_auto
  viewers/         spike_viewer, spectral_viewer, signal_viewer, artifact_manual (block definitions)
  graph/           graph, engine, cache, live, grouping, serialize, template, package
    nodes/         data_node, processor_node, sink_node, group_node
  gui/
    main_window/   window + one file per toolbar section
    canvas/        scene, view, items/ (one file per block shape, inline param panel)
    viewers/       live viewer windows (base, spike/spectral/signal/artifact windows)
    scopes/        scope widgets + live scope window
    dialogs/, widgets/, live_controller.py
tests/             one test file per area (framework, legacy equivalence, editors, viewers, formats, GUI)
```
