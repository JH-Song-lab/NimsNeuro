# NIMS Neuro

A desktop app for analysing neural recordings (spikes, LFP, EEG). You build the analysis as a block
diagram: drop a recording on the canvas, connect processing blocks to it, and open windows to look at
the results. No code is needed.

Version 2.0, pre-beta. File formats and the workspace format may still change.

## What it does

- Reads Intan, Blackrock, Spike2, TDT, Open Ephys, Neuralynx, Plexon, SpikeGLX, NWB, EDF/BDF,
  BrainVision, EEGLAB, MATLAB and other formats. Only the header is read when a file is loaded; the
  data is read when a block needs it.
- Filtering, re-referencing, line-noise removal, artifact marking, bad-channel interpolation, ICA.
- Spike sorting in three steps: detection (drag the threshold on each channel), clustering, curation.
- Power spectra, band power, spectrograms, coherence and other connectivity measures.
- Events and epochs: ERPs, PSTH, time-frequency (ERSP/ITC), measurements with cursors.
- Statistics on result tables: t-tests, ANOVA, correlation, descriptive statistics.
- Open a block and press Default ▸ Set as default to start new blocks of that kind with your settings.
- When you change a parameter, every open window updates. Results are cached, so only the blocks after
  the change are computed again.
- The same pipeline can run over a folder of recordings, with an optional parameter sweep.
- Figures are exported at journal sizes (85 / 114 / 174 mm) as PNG, TIFF, SVG or PDF.
- Saves to NWB, MATLAB, Kilosort binary, EDF, FIF and CSV; result tables to CSV or Excel.
- A pipeline can be saved as a template, and a workspace can be packed together with its recordings
  to give to someone else.

## Install (Windows)

1. Windows 11: turn off Smart App Control first (Windows Security > App & browser control).
2. Download the [ZIP](https://github.com/JH-Song-lab/NimsNeuro/archive/refs/heads/main.zip) and extract it, or use git:
   ```
   git clone https://github.com/JH-Song-lab/NimsNeuro.git
   ```
3. Double-click `install_nims.bat`. It installs Miniforge if conda is missing, creates the conda
   environment `nimsneuro` and puts a shortcut on the desktop.
4. Start the app with `run_nims.bat` or the shortcut.

The program itself is in `app/`; the files to double-click are next to it.

The app checks for a newer version when it starts and shows a button at the bottom when there is one
(Help > Updates turns this off). You can also double-click `update_nims.bat`. Step-by-step instructions and troubleshooting are in
[SETUP.md](SETUP.md) (Korean). To remove the app, double-click `uninstall_nims.bat` and tick what to remove.

Without the installer (Python 3.10 or newer):

```
cd NimsNeuro/app
pip install -e .
python -m nims                 # empty workspace
python -m nims project.nimsws  # open a saved workspace
```

Optional extras: `pip install -e ".[isosplit,spatial3d,iclabel,fast]"`.

## Documentation

- [MANUAL_ko.md](MANUAL_ko.md): user manual with the full list of blocks and formats (Korean)
- [SETUP.md](SETUP.md): installing on a new PC (Korean)
- [DEVELOPING.md](https://github.com/JH-Song-lab/NimsNeuro/blob/dev/dev/DEVELOPING.md): writing new blocks, readers and writers (Korean)

The app also ships with an example workspace: Help > Examples > "Demo - all features".

## Adding a block

Each block is one Python file; the folder it sits in decides the menu it appears in. Blocks of your own can live
outside the program folder. How to write them, and the tests, are on the development branch:
[DEVELOPING.md](https://github.com/JH-Song-lab/NimsNeuro/blob/dev/dev/DEVELOPING.md) (Korean).

## Code from others

`app/nims/modlib/external/importrhsutilities.py` is from
[Intan Technologies](https://github.com/Intan-Technologies/load-rhs-notebook-python), licensed under the GNU General
Public License, version 3 (`COPYING` in the same folder).
