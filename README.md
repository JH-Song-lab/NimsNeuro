# NimsNeuro
Universal signal processing tools for DGIST NIMS

## Run
```
python -m nims                 # empty workspace
python -m nims my.nimsws       # open a workspace
python tests/run_tests.py      # headless tests (or: python -m pytest tests)
```
The legacy single-file app is still available as `python UItest.py`.

## Concepts
The workspace is a block diagram (Simulink style):

| Block | Meaning |
|---|---|
| **Data** (blue box) | a raw recording (.rhs, .ns*, .smr, TDT block, .csv) or a saved `.npz`. Shows a brief summary; double-click for the full header. |
| **Processor** (triangle) | one processing function. Double-click to set parameters. Processor → processor links run in sequence without storing anything. |
| **RAM** (green) | keeps the result in memory. |
| **Save** (orange) | writes the result to a `.npz` file and remembers the path. |
| **Group** | a sub-pipeline (select blocks → Group). Double-click to open it. Save it as a template (`.nimspipe`) to reuse the same steps and parameters. |

RAM and Save blocks have an output, so they can feed the next pipeline. A block that already holds its
result is reused, and nothing upstream of it is recomputed. When a parameter changes, every output block
downstream is marked *out of date* until you run it again.

Files:
- `.nimsws` is the workspace: the graph, parameters and file paths only (relative paths when possible).
- `.nimspipe` is a pipeline template.
- `.nimspkg` is a zip of the workspace plus every file it links to (toolbar **Pack** / **Unpack**).

## Blocks and scopes (ported from UItest.py)

| Category | Block | Output | Legacy source |
|---|---|---|---|
| Basic | Select, Epoch (fixed) | Continuous / Epoched | – |
| Filter | Highpass, Lowpass, Notch (causal `lfilter` by default, like the legacy app) | Continuous | `butter_highpass`, `butter_lowpass`, `notchFilter` |
| Filter | Smooth (Median / Gaussian / Savitzky-Golay), Re-reference (CAR / CMR) | Continuous | `smoothFilter`, `carFilter`, `cmrFilter` |
| Filter | Bandpass (SOS, zero phase) | Continuous | – |
| Spectral | PSD (Welch), Spectrogram | Spectrum / Spectrogram | `psd`, `spectrogram` |
| Spike | Spike Detect (Low / High / Both thresholds) | Spikes | `spikeDetect_*Threshold` |
| Spike | Spike Cluster (PCA + KMeans / GMM / Isosplit, quality metrics) | Clusters | `pushButton_runClustering_pressed` |

Scopes: Traces (all channels), Channels (individual), Spatial 3D, Spectrum (PSD + band power),
Spectrogram, Spike waveforms, Spike geometry (probe layout), Clusters (PCA + quality).
Select a data/result block → toolbar **Scope**, or right-click → Scope.

## Adding a processing block
Create one file in the matching folder, e.g. `nims/processing/filter/gain.py` (or a `.py` file in a folder
listed in the `NIMS_PLUGIN_PATH` environment variable). The palette, the parameter dialog and port type
checking are all generated from the declaration:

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

Readers: one file in `nims/io/readers/` with `@reader(...)`.
Scopes: one file in `nims/gui/scopes/` with `@register_scope(name, DataType)`.
Data types: one file in `nims/data/`.

## Layout (one block / feature per file)
```
nims/
  core/            params.py (parameter schema), registry.py (@processor/@reader), channels.py
  data/            base, signal, epoched, spectrum, spectrogram, spikes, clusters, probe
  io/readers/      nims_npz, intan_rhs, blackrock_nsx, spike2_smr, tdt_block, csv_table
  io/vendor/       importrhsutilities.py (Intan)
  processing/
    basic/         select, epoch_fixed
    filter/        bandpass, highpass, lowpass, notch, smooth, rereference
    spectral/      psd, spectrogram, band_power
    spike/         detect, threshold, cluster, pca, quality
  graph/           graph.py, engine.py, grouping.py, serialize.py, template.py, package.py
    nodes/         data_node, processor_node, sink_node, group_node
  gui/
    main_window/   window + one file per toolbar section (workspace, block, pipeline, run,
                   visualize actions, context menus, toolbar)
    canvas/        scene, view, items/ (one file per block shape)
    dialogs/       param_dialog, details_dialog, sink_dialog
    scopes/        traces, channels, spatial_3d, spectrum, spectrogram,
                   spike_waveforms, spike_geometry, clusters
tests/             test_graph.py (framework), test_processing.py (legacy equivalence)
```
