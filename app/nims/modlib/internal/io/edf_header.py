"""EDF/EDF+/BDF header and annotation parsing for metadata-only probes.

MNE's reader scans every data record for EDF+ annotations when it opens a file; this reads the
fixed header and then only the annotation bytes of each record (one small read per record).
"""
from __future__ import annotations

import os

ANNOTATION_LABELS = ("EDF Annotations", "BDF Annotations")
MAX_RECORDS_FOR_ANNOTATIONS = 200_000


def _decode(text: bytes) -> str:
    """EDF+ annotation text is UTF-8 (older writers used Latin-1)."""
    try:
        return text.decode("utf-8")
    except UnicodeDecodeError:
        return text.decode("latin-1")


def _parse_tals(raw: bytes) -> list[tuple[float, float, str]]:
    out = []
    for tal in raw.split(b"\x00"):
        if not tal:
            continue
        parts = tal.split(b"\x14")
        head = parts[0].split(b"\x15")
        try:
            onset = float(head[0])
            duration = float(head[1]) if len(head) > 1 and head[1] else 0.0
        except ValueError:
            continue
        for text in parts[1:]:
            if text:
                out.append((onset, duration, _decode(text)))
    return out


def edf_dimensions(path: str) -> dict[str, str]:
    """{channel label: physical dimension} of an EDF / BDF file, from its header only (MNE gives "n/a" for a unit it
    does not know, e.g. g or a.u.)."""
    with open(path, "rb") as fh:
        h = fh.read(256)
        ns = int(h[252:256])
        sig = fh.read(256 * ns)

    def field(offset, width):
        return [sig[offset + i * width: offset + (i + 1) * width].decode("latin-1").strip() for i in range(ns)]
    return dict(zip(field(0, 16), field(ns * (16 + 80), 8)))


def read_edf_header(path: str) -> dict:
    """n_channels, n_samples, fs (highest channel rate, as MNE), labels, bad intervals."""
    with open(path, "rb") as fh:
        h = fh.read(256)
        bdf = h[:1] == b"\xff"
        ns = int(h[252:256])
        n_rec = int(h[236:244])
        dur = float(h[244:252])
        sig = fh.read(256 * ns)

        def field(offset, width):
            return [sig[offset + i * width: offset + (i + 1) * width].decode("latin-1").strip() for i in range(ns)]
        labels = field(0, 16)
        spr = [int(v) for v in field(ns * (16 + 80 + 8 + 8 + 8 + 8 + 8 + 80), 8)]
        bps = 3 if bdf else 2
        rec_bytes = sum(spr) * bps
        header_bytes = 256 * (ns + 1)
        if n_rec < 0 and rec_bytes:
            n_rec = (os.path.getsize(path) - header_bytes) // rec_bytes
        ann = [i for i, lb in enumerate(labels) if lb in ANNOTATION_LABELS]
        data_idx = [i for i in range(ns) if i not in ann]
        tals = []
        if ann and 0 < n_rec <= MAX_RECORDS_FOR_ANNOTATIONS:
            parts = [(sum(spr[:a]) * bps, spr[a] * bps) for a in ann]  # every annotation signal (there may be several)
            for r in range(n_rec):
                for offset, size in parts:
                    fh.seek(header_bytes + r * rec_bytes + offset)
                    tals += _parse_tals(fh.read(size))
    max_spr = max((spr[i] for i in data_idx), default=0)
    end = n_rec * dur  # MNE leaves out annotations past the end of the recording; so does the count here
    tals = [tal for tal in tals if tal[0] <= end]
    return {"n_channels": len(data_idx), "n_samples": n_rec * max_spr, "fs": max_spr / dur if dur else None,
            "labels": [labels[i] for i in data_idx], "n_records": n_rec, "record_s": dur,
            "edf_plus": h[192:197].decode("latin-1") if not bdf else h[192:236].decode("latin-1").strip(),
            "bad_intervals": [[o, o + d] for o, d, t in tals if t.lower().startswith("bad")],
            "annotations": [[o, d, t] for o, d, t in tals if not t.lower().startswith("bad")][:1000],
            "n_annotations": sum(1 for _, _, t in tals if not t.lower().startswith("bad")),
            "annotations_scanned": bool(ann) and n_rec <= MAX_RECORDS_FOR_ANNOTATIONS}
