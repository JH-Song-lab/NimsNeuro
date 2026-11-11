"""Data Editor blocks: change the data's structure — its channels, time span or sampling rate (channel / time editor,
set start time, stitch, downsample, resample), one per file. After them the data no longer lines up one-to-one with
other data, which is why they have a palette of their own. _artifact_detect.py is a helper of the Artifact rejection
block (nims/viewers/artifact_rejection.py, category Preprocess: it marks artifacts and keeps the structure)."""
