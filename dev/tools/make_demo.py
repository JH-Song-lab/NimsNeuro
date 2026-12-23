"""Build the example "Demo - all features": every block on synthetic signals (Signal generator), one topic per
row with a note saying what you can do there and how.

    python dev/tools/make_demo.py                     # (re)write examples/Demo - all features
    python dev/tools/make_demo.py --example NAME      # under another example name
    python dev/tools/make_demo.py OUT.nimsws          # a plain workspace file instead

Run it again when blocks change (renamed parameters, ports), then check the example opens and runs.
"""
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "app")
sys.path.insert(0, ROOT)

from nims.framework.core import registry as R  # noqa: E402

R.import_all(R.MODULES_PACKAGE, windows=False)

from nims.framework.graph import foreach as F  # noqa: E402
from nims.framework.graph import model as M  # noqa: E402
from nims.framework.graph.grouping import group_nodes  # noqa: E402
from nims.framework.graph.serialize import Workspace  # noqa: E402
from nims.modules.processor.custom import signal_generator as SG  # noqa: E402
from nims.modlib.internal.statistics.common import dump_list  # noqa: E402
from nims.modlib.internal.statistics.groups import dump_map  # noqa: E402
from nims.modlib.internal.synth import presets  # noqa: E402

DX, DY = 250.0, 430.0          # grid step (block columns, section rows)
X0 = 480.0                     # first block column (the section note sits left of it)
V = 120.0                      # vertical step between stacked blocks in a row

ARGS = sys.argv[1:] or ["--example", "Demo - all features"]
EXAMPLE = ARGS[0] == "--example"

g = M.Graph()


def at(col, row, dy=0.0):
    return (X0 + col * DX, row * DY + dy)


def P(name, col, row, dy=0.0, mode="min", **params):
    n = M.ProcessorNode(name, params=params or None, pos=at(col, row, dy))   # default name: the notes explain
    n.view_mode = mode
    return g.add_node(n)


def ram(col, row, dy=0.0):
    return g.add_node(M.SinkNode("ram", pos=at(col, row, dy)))


def C(a, ap, b, bp):
    g.connect(a, ap, b, bp)


NOTES = [
    ("1. Synthetic recording",
     "Generate a recording without a file: 32 channels on a linear probe through cortex and CA1, brain states "
     "that change over time, 48 neurons firing with them, heartbeat, breathing and movement artifacts, "
     "electrode and amplifier noise.",
     "Double-click Signal generator to edit its list of signals. Channels, duration and seed are on the block."),
    ("2. Preprocessing",
     "Remove line noise, mark artifacts, interpolate bad channels and re-reference (CAR). Marked parts are not "
     "cut out; later blocks skip them.",
     "Set the values on each block. Movement artifacts are found automatically; bad channels 25 and 27 are typed "
     "in Artifact rejection. With Live on, open a view, change a value and the view updates. Change it back and "
     "the earlier result comes back at once."),
    ("3. LFP, spectra, connectivity",
     "PSD, spectrogram, band power (table and electrode map), FOOOF, ripple detection, coherence, PLV, Granger "
     "causality, cross-correlation, phase-amplitude coupling, entropy, Hilbert amplitude.",
     "Downsample and Frequency filter make the LFP. Double-click Spectral analysis for the PSD, band and "
     "spectrogram tabs. Channel editor picks the 4 channels used for connectivity."),
    ("4. Spike sorting",
     "Detect, cluster and curate spikes, then measure units: waveform metrics, ISI, correlograms, firing rate, "
     "bursts, spike-triggered average, template realignment, and a comparison of two sortings.",
     "In Spike Detection, drag the threshold line of each channel. In Spike Curation, label, merge or split "
     "clusters. Unit Filter passes only the units you keep."),
    ("5. Events and epochs",
     "Read events from the recording, remove stimulus artifacts, cut epochs, average them (ERP), subtract "
     "conditions, compute time-frequency maps (ERSP), measure peaks, and make a PSTH.",
     "Events reads the stim and sham events stored in the recording (every 0.5 s). Double-click Measure and drag "
     "the window over the response."),
    ("6. Edit and save",
     "Split and join channels or time, add a virtual channel (ch1-ch16), take an envelope, resample, set the "
     "start time, smooth, and save in another format.",
     "Double-click Channel editor or Time editor and pick channels or ranges. To write a file, right-click the RAM "
     "block, choose Output settings... and pick Save and a format: NWB, EDF+, MATLAB, FIF, Kilosort binary, Intan, "
     "CSV or Excel."),
    ("7. Batch runs and statistics",
     "Run the blocks inside a For each frame once per file in a folder, or once per combination of parameter "
     "values. The results are collected into one table for statistics and plots.",
     "This frame uses no files: 3 seeds x 3 detection thresholds = 9 runs. Press Run on the frame. Sweep sets "
     "the values. Describe sums up the 9 runs per threshold; Filter rows picks one threshold per group and "
     "Repeated-measures ANOVA compares them (the same 3 seeds in every group)."),
    ("8. Extending",
     "Use a formula without writing code, write your own Python, and group blocks into one.",
     "Double-click Expression or Python to edit it. Right-click the group and choose Open group. A new block type "
     "is one .py file in the modules folder."),
    ("9. Comparing recordings",
     "Compare a number between two groups of recordings, and see whether two numbers go together. One wire is one "
     "recording.",
     "4 control recordings and 4 with a stronger 6 Hz rhythm. Double-click t-test: theta differs, alpha does not. "
     "Double-click Pearson correlation: the stronger theta is, the lower the spectral entropy. Other tests are in the "
     "Statistics menu under Two groups, 3+ groups and Relation."),
]


def note(row, color="yellow"):
    title, what, how = NOTES[row]
    text = f"{title}\n\nWhat you can do\n{what}\n\nHow\n{how}"
    return g.add_note(M.Note(text=text, pos=(20.0, row * DY - 150.0), size=(330.0, 330.0), color=color))


# ── title note ───────────────────────────────────────────────────────────────────────────────────────────
g.add_note(M.Note(text=(
    "NIMS Neuro demo\n\n"
    "What you can do\nBuild a processing pipeline from blocks and see the results while you change parameters. "
    "All data here comes from the Signal generator, so no files are needed. One topic per row.\n\n"
    "How\nDrag blocks from the palette and connect their ports. Double-click a view block (monitor icon) to open "
    "its window. Turn on Live to update open windows on every change."),
    pos=(20.0, -420.0), size=(1000.0, 220.0), color="blue"))

# ── 1. realistic synthetic recording ─────────────────────────────────────────────────────────────────────
rec, sigs = SG.preset_signals(presets.BRAIN_STATES)
for s in sigs:
    if s.kind == SG.ELECTRODES:
        s.settings.broken = 2                       # two broken contacts (25, 27 with seed 7) → bad-channel steps
sigs.append(SG.new_signal(SG.ARTIFACTS, sigs, count=3, length_ms=150.0, amplitude_uv=2500.0))   # movement
gen = P("Signal generator", 0, 0, mode="normal", seed=7, duration=20.0,
        signals=SG.format_signals(sigs), **rec)
raw_view = P("Signal view", 2, 0)
C(gen, "out", raw_view, "in")
sat = P("Saturation blanking", 3, 0)
C(gen, "out", sat, "in")
note(0)

# ── 2. preprocessing chain ───────────────────────────────────────────────────────────────────────────────
line = P("Line noise removal", 0, 1, mode="normal", freq=60.0)
art = P("Artifact rejection", 1, 1, mode="normal", auto=True, jump=False, bad_channels="25, 27")
bad = P("Bad channel interpolation", 2, 1, mode="normal")
car = P("Re-reference", 3, 1, mode="normal")
clean = ram(4, 1)
clean_view = P("Signal view", 5, 1)
C(gen, "out", line, "in"); C(line, "out", art, "in"); C(art, "out", bad, "in"); C(bad, "out", car, "in")
C(car, "out", clean, "in"); C(clean, "out", clean_view, "in")
note(1, color="green")

# ── 3. LFP, spectra, connectivity ────────────────────────────────────────────────────────────────────────
ds = P("Downsample", 0, 2)
ds.params.mode, ds.params.target_fs = "Target rate", 1000.0
lp = P("Frequency filter", 1, 2)
lp.params.mode, lp.params.high = "Low-pass", 300.0
lfp = ram(2, 2)
C(clean, "out", ds, "in"); C(ds, "out", lp, "in"); C(lp, "out", lfp, "in")
spec = P("Spectral analysis", 3, 2, mode="normal", segment=2.0)
C(lfp, "out", spec, "in")
for i, (v, port) in enumerate([("Spectrum view", "psd"), ("Spectrogram view", "spectrogram"),
                               ("Spectrum map view", "psd")]):
    C(spec, port, P(v, 4, 2, dy=(i - 1) * V), "in")
bands_tab = P("Table view", 5, 2, dy=-V)
emap = P("Electrode map view", 5, 2)
C(spec, "bands", bands_tab, "in"); C(spec, "bands", emap, "in")
fooof = P("FOOOF (specparam)", 5, 2, dy=V, width_lo=2.5)
fooof_tab = P("Table view", 6, 2, dy=V)
C(spec, "psd", fooof, "in"); C(fooof, "table", fooof_tab, "in")
rip = P("Oscillation events", 6, 2, dy=-V, band_lo=150.0, band_hi=250.0)
rip_ev = P("Event view", 7, 2, dy=-V)
C(lfp, "out", rip, "in"); C(rip, "events", rip_ev, "in")
pick = P("Channel editor", 7, 2, dy=V * 0.5, groups="4, 12, 20, 28")
C(lfp, "out", pick, "in")
conn = []
for i, name in enumerate(["Coherence", "Phase locking (PLV)", "Granger causality", "Cross-correlation",
                          "Phase-amplitude coupling", "Entropy & complexity"]):
    kw = {"Phase-amplitude coupling": dict(phase_lo=6.0, phase_hi=10.0, amp_lo=30.0, amp_hi=80.0),
          "Granger causality": dict(order_mode="Fixed", order=20)}.get(name, {})
    n = P(name, 8 + (i % 3), 2, dy=-V + (i // 3) * V, **kw)
    C(pick, "out1", n, "in")
    conn.append(n)
conn_tab = P("Table view", 11, 2, dy=-V)
C(conn[0], "table", conn_tab, "in")
hil = P("Hilbert (amplitude & phase)", 8, 2, dy=V, low=6.0, high=10.0)
hil_view = P("Signal view", 9, 2, dy=V)
C(pick, "out1", hil, "in"); C(hil, "amplitude", hil_view, "in")
note(2)

# ── 4. spike sorting ─────────────────────────────────────────────────────────────────────────────────────
bp = P("Frequency filter", 0, 3)
hp = ram(1, 3)
C(clean, "out", bp, "in"); C(bp, "out", hp, "in")
ov = P("Signal view", 1, 3, dy=V * 1.3)
det = P("Spike Detection", 2, 3, mode="normal")
clu = P("Spike Clustering", 3, 3, mode="normal")
cur = P("Spike Curation", 4, 3, mode="normal")
uf = P("Unit Filter", 5, 3)
C(hp, "out", det, "in"); C(det, "spikes", clu, "spikes")
C(clu, "clusters", cur, "clusters"); C(hp, "out", cur, "signal"); C(cur, "clusters", uf, "clusters")
C(hp, "out", ov, "in"); C(uf, "clusters", ov, "spikes")
for i, v in enumerate(["Cluster view", "Spike waveform view", "Probe spike view"]):
    C(uf, "clusters", P(v, 6, 3, dy=(i - 1) * V), "in")
tables = []
for i, name in enumerate(["Waveform metrics", "ISI Histogram", "Correlogram", "Firing Rate", "Burst detection"]):
    n = P(name, 7 + (i % 3), 3, dy=-V + (i // 3) * V)
    C(uf, "clusters", n, "spikes")
    tables.append(n)
wm_tab = P("Table view", 10, 3, dy=-V)
C(tables[0], "table", wm_tab, "in")
sta = P("Spike-triggered average", 9, 3)
C(uf, "clusters", sta, "spikes"); C(lfp, "out", sta, "signal")
tr = P("Template realign", 7, 3, dy=V)
C(uf, "clusters", tr, "clusters"); C(hp, "out", tr, "signal")
clu2 = P("Spike Clustering", 8, 3, dy=V, algorithm="GMM")
cmp_ = P("Unit comparison", 9, 3, dy=V)
C(det, "spikes", clu2, "spikes"); C(clu, "clusters", cmp_, "spikes1"); C(clu2, "clusters", cmp_, "spikes2")
note(3, color="pink")

# ── 5. stimulation, events, epochs ───────────────────────────────────────────────────────────────────────
ss = []
ss.append(SG.new_signal(SG.NOISE, ss, color=SG.PINK, rms_uv=8.0))
ss.append(SG.new_signal(SG.LINE, ss, amplitude_uv=10.0))
ss.append(SG.new_signal(SG.WAVEFORM, ss, freq_hz=8.0, amplitude=15.0, freq_spread_pct=5.0,
                        phase_across=SG.PHASE_STEP, phase_step_deg=20.0))
ss.append(SG.new_signal(SG.SPIKES, ss, units=2, rate_hz=8.0, amplitude_uv=120.0, burst_after_events=True))
ss.append(SG.new_signal(SG.EVENTS, ss, label="stim", alternate=True, label2="sham", interval_s=0.5, first_s=0.5,
                        stop_s=29.0, jitter_ms=20.0, evoked_uv=40.0, artifact_uv=400.0, amp_spread_pct=30.0))
STIM = dict(n_channels=8, duration=30.0, seed=3, signals=SG.format_signals(ss))
gen2 = P("Signal generator", 0, 4, mode="normal", **STIM)
ev = P("Events", 1, 4, dy=-V * 1.2, source="From recording")
evv = P("Event view", 2, 4, dy=-V * 1.2)
stim = P("Stim artifact removal", 1, 4, dy=V * 0.4, mode="normal")
ep = P("Epochs", 2, 4, dy=V * 0.4, mode="normal", before=0.3, after=0.7, baseline="mean before onset")
C(gen2, "out", ev, "in"); C(ev, "out", evv, "in")
C(gen2, "out", stim, "in"); C(ev, "out", stim, "events"); C(stim, "out", ep, "in"); C(ev, "out", ep, "events")
epv = P("Epochs view", 3, 4, dy=-V * 1.2)
C(ep, "out", epv, "in")
for i, (name, kw, vname) in enumerate([
        ("Epoch average", {}, "Signal view"),
        ("Condition difference", dict(label_a="stim", label_b="sham"), "Signal view"),
        ("Epoch time-frequency", {}, "Time-frequency view")]):
    n = P(name, 3, 4, dy=-V * 0.2 + i * V, **kw)
    C(ep, "out", n, "in"); C(n, "out", P(vname, 4, 4, dy=-V * 0.2 + i * V), "in")
meas = P("Measure", 5, 4, dy=-V * 1.2, mode="normal", start=0.02, end=0.05, polarity="min")
meas_tab = P("Table view", 6, 4, dy=-V * 1.2)
bar = P("Bar / box plot view", 7, 4, dy=-V * 1.2)
C(ep, "out", meas, "epochs"); C(meas, "out", meas_tab, "in"); C(meas, "out", bar, "in")
bp2 = P("Frequency filter", 5, 4, dy=V)
det2 = P("Spike Detection", 6, 4, dy=V)
psth = P("PSTH", 7, 4, dy=V, before=0.1, after=0.2, bin_ms=2.0, split_labels=True)
psth_bar = P("Bar / box plot view", 8, 4, dy=V)
C(stim, "out", bp2, "in"); C(bp2, "out", det2, "in")
C(det2, "spikes", psth, "spikes"); C(ev, "out", psth, "events"); C(psth, "table", psth_bar, "in")
note(4, color="green")

# ── 6. editing, conversion, saving ───────────────────────────────────────────────────────────────────────
rec_n, sigs_n = SG.preset_signals(presets.NERVE)
gen3 = P("Signal generator", 0, 5, mode="normal", seed=5, duration=12.0,
         signals=SG.format_signals(sigs_n), **rec_n)
che = P("Channel editor", 1.3, 5, dy=-V, mode="normal", groups="1-8; 9-16; diff=ch1-ch16")
tme = P("Time editor", 1.3, 5, dy=V, mode="normal", ranges="0-6; 6-12")
C(gen3, "out", che, "in"); C(gen3, "out", tme, "in")
stc = P("Stitch (channels)", 2.6, 5, dy=-V * 1.3)
env = P("Envelope", 2.6, 5, dy=-V * 0.3)
stt = P("Stitch (time)", 2.6, 5, dy=V)
C(che, "out1", stc, "in1"); C(che, "out2", stc, "in2"); C(che, "out3", env, "in")
C(tme, "out1", stt, "in1"); C(tme, "out2", stt, "in2")
sm = P("Smooth", 3.6, 5, dy=-V * 1.3)
envv = P("Signal view", 3.6, 5, dy=-V * 0.3)
rs = P("Resample", 3.6, 5, dy=V, target_fs=2000.0)
sst = P("Set start time", 4.6, 5, dy=V, start=100.0)
C(stc, "out", sm, "in"); C(env, "out", envv, "in"); C(stt, "out", rs, "in"); C(rs, "out", sst, "in")
C(sst, "out", ram(5.8, 5, dy=V), "in")
note(5)

# ── 7. batch processing: For each with a sweep (no files) + statistics ───────────────────────────────────
fr = F.new_frame(g, pos=at(0, 6, -150), size=(1000.0, 300.0))
fr.set_source(mode=M.ForEachNode.NONE)
ss4 = []
ss4.append(SG.new_signal(SG.NOISE, ss4, rms_uv=10.0))
ss4.append(SG.new_signal(SG.SPIKES, ss4, units=2, rate_hz=10.0, amplitude_uv=60.0))
inner = []
for i, (name, kw) in enumerate([
        ("Signal generator", dict(n_channels=4, duration=10.0, signals=SG.format_signals(ss4))),
        ("Frequency filter", {}), ("Spike Detection", {}),
        ("Firing Rate", dict(unit_mode="per channel"))]):
    n = fr.inner.add_node(M.ProcessorNode(name, pos=at(0.8 + i * 0.85, 6, 20), params=kw or None))
    n.view_mode = "min"
    inner.append(n)
fgen, fbp, fdet, frate = inner
fr.inner.connect(fgen, "out", fbp, "in")
fr.inner.connect(fbp, "out", fdet, "in")
fr.inner.connect(fdet, "spikes", frate, "spikes")
fr.inner.connect(frate, "table", fr.output_nodes()[0], "in")
fr.set_sweep([{"node": fgen.id, "param": "seed", "values": [1, 2, 3]},
              {"node": fdet.id, "param": "low_sd", "values": [-3.5, -4.5, -5.5]}])
THR = "Spike Detection: Low threshold (× σ)"
loop_tab = P("Table view", 5, 6, dy=-V * 0.5)
loop_bar = P("Bar / box plot view", 5, 6, dy=V * 0.5)
SEED = "Signal generator: Random seed"
desc = P("Describe", 5.9, 6, dy=-V * 0.5, values=dump_list(["mean_rate_hz"]), split=dump_list([THR]), sample=SEED)
anova = P("Repeated-measures ANOVA", 6.9, 6, dy=V * 0.5, values=dump_list(["mean_rate_hz"]), sample=SEED,
          group_names=dump_map({"1": "-3.5", "2": "-4.5", "3": "-5.5"}))
for n in (loop_tab, loop_bar, desc):
    C(fr, "table", n, "in1" if n is desc else "in")
for k, limit in enumerate(("-3.5", "-4.5", "-5.5"), 1):     # one group per threshold; the same 3 seeds in each
    part = P("Filter rows", 5.9, 6, dy=V * (k - 0.5), column=THR, op="=", value=limit)
    C(fr, "table", part, "in"); C(part, "out", anova, f"in{k}.1")
desc_tab = P("Table view", 6.9, 6, dy=-V * 0.5)
anova_tab = P("Table view", 7.9, 6, dy=V * 0.5)
C(desc, "out", desc_tab, "in"); C(anova, "out", anova_tab, "in")
note(6, color="pink")

# ── 8. extensibility: Expression, Python, group ──────────────────────────────────────────────────────────
gen4 = P("Signal generator", 0, 7, **STIM)
expr = P("Expression", 1, 7, dy=-V * 0.6, mode="normal", formula="x - chmean(x)")
exprv = P("Signal view", 2, 7, dy=-V * 0.6)
py = P("Python", 3, 7, dy=-V * 0.6, mode="normal", code=(
    "# your own code as a block (numpy, scipy available)\n"
    "rms = np.sqrt(np.mean(x.data.astype(float) ** 2, axis=1))\n"
    "return {\"channel\": x.channels, \"rms (µV)\": rms}\n"), returns="Table")
pyt = P("Table view", 4, 7, dy=-V * 0.6)
C(gen4, "out", expr, "x"); C(expr, "out", exprv, "in"); C(gen4, "out", py, "in1"); C(py, "out", pyt, "in")
gin = P("Frequency filter", 1, 7, dy=V, low=6.0, high=10.0)
genv = P("Envelope", 2, 7, dy=V)
grpv = P("Signal view", 3, 7, dy=V)
C(gen4, "out", gin, "in"); C(gin, "out", genv, "in"); C(genv, "out", grpv, "in")
grp = group_nodes(g, {gin.id, genv.id})
grp.pos = at(1.3, 7, V)
note(7, color="grey")

# ── 9. statistics on plain wires: two groups of recordings ───────────────────────────────────────────────
ttest = P("t-test", 3, 8, dy=V, values=dump_list(["power"]), split=dump_list(["band"]),
          group_names=dump_map({"1": "ctrl", "2": "strong"}))
relation = P("Pearson correlation", 3, 8, dy=V * 4, x_values=dump_list(["power"]), y_values=dump_list(["spectral_entropy"]),
             split=dump_list(["band"]))
for k, amplitude in enumerate((9.0, 10.0, 11.0, 12.0, 18.0, 20.0, 22.0, 24.0)):
    ss9 = []
    ss9.append(SG.new_signal(SG.NOISE, ss9, color=SG.PINK, rms_uv=20.0))
    ss9.append(SG.new_signal(SG.WAVEFORM, ss9, freq_hz=6.0, amplitude=amplitude))
    one = P("Signal generator", 0, 8, dy=k * V, n_channels=2, fs=500.0, duration=20.0, seed=90 + k,
            signals=SG.format_signals(ss9))
    one.title = f"{'ctrl' if k < 4 else 'strong'} {k % 4 + 1}"
    bands = P("Spectral analysis", 1, 8, dy=k * V, delta=False, beta=False, gamma=False, high_gamma=False)
    entropy = P("Entropy & complexity", 2, 8, dy=k * V, sample=False, permutation=False, lz=False, hjorth=False)
    C(one, "out", bands, "in"); C(one, "out", entropy, "in")
    C(bands, "bands", ttest, f"in{k // 4 + 1}.{k % 4 + 1}")
    C(bands, "bands", relation, f"x{k + 1}"); C(entropy, "table", relation, f"y{k + 1}")
note(8, color="yellow")


if __name__ == "__main__":
    ws = Workspace(g)
    from nims.framework.core import code_approval
    code_approval.approve_all(g.iter_all(), "tools/make_demo.py")   # this script's own code (developer's)
    if EXAMPLE:
        from nims.framework.graph.examples import save_as_example
        print(save_as_example(ws, ARGS[1]))
    else:
        ws.save(ARGS[0])
        print("saved", ARGS[0], len(g.nodes), "nodes")
