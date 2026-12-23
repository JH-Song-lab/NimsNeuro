"""Frequency band settings shared by the Spectral analysis (its "bands" table) and the Coherence block
(not a block itself).

The standard bands (Delta … High Gamma, nims/modlib/internal/spectral/band_power.py) each get a check box and
two editable edges, plus two custom bands with a name of their own. The fields are hidden on the
block face: they are edited in the block's own window (the Spectral analysis's "Band power" box, the
Coherence settings window); a block face can show bands_text() as a summary line.

A block's params class lists BandFields first among its bases so the band settings come last in
the window (dataclass fields follow the reversed base order):

    @dataclass
    class CoherenceParams(BandFields, CoherenceOptions): ...
"""
from __future__ import annotations

from dataclasses import dataclass

from nims.api import param
from nims.modlib.internal.spectral.band_power import BANDS

_D, _T, _A, _B, _G, _H = BANDS


def _on(band, on=True):
    return param(on, label=band[0], help=f"Include the {band[0]} band", hidden=True)


def _edge(band, value, which, key):
    return param(float(value), label=f"   {band[0]} {which} (Hz)", min=0.0, decimals=2, hidden=True,
                 show=lambda p: bool(getattr(p, key)))


@dataclass
class BandFields:
    delta: bool = _on(_D)
    delta_lo: float = _edge(_D, _D[1], "from", "delta")
    delta_hi: float = _edge(_D, _D[2], "to", "delta")
    theta: bool = _on(_T)
    theta_lo: float = _edge(_T, _T[1], "from", "theta")
    theta_hi: float = _edge(_T, _T[2], "to", "theta")
    alpha: bool = _on(_A)
    alpha_lo: float = _edge(_A, _A[1], "from", "alpha")
    alpha_hi: float = _edge(_A, _A[2], "to", "alpha")
    beta: bool = _on(_B)
    beta_lo: float = _edge(_B, _B[1], "from", "beta")
    beta_hi: float = _edge(_B, _B[2], "to", "beta")
    gamma: bool = _on(_G)
    gamma_lo: float = _edge(_G, _G[1], "from", "gamma")
    gamma_hi: float = _edge(_G, _G[2], "to", "gamma")
    high_gamma: bool = _on(_H)
    high_gamma_lo: float = _edge(_H, _H[1], "from", "high_gamma")
    high_gamma_hi: float = _edge(_H, _H[2], "to", "high_gamma")
    custom1: bool = param(False, label="Custom band 1", hidden=True, help="A band of your own")
    custom1_name: str = param("Custom 1", label="   Name", hidden=True, recording=False,
                              show=lambda p: p.custom1)
    custom1_lo: float = param(30.0, label="   From (Hz)", min=0.0, decimals=2, hidden=True, show=lambda p: p.custom1)
    custom1_hi: float = param(50.0, label="   To (Hz)", min=0.0, decimals=2, hidden=True, show=lambda p: p.custom1)
    custom2: bool = param(False, label="Custom band 2", hidden=True, help="Another band of your own")
    custom2_name: str = param("Custom 2", label="   Name", hidden=True, recording=False,
                              show=lambda p: p.custom2)
    custom2_lo: float = param(11.0, label="   From (Hz)", min=0.0, decimals=2, hidden=True, show=lambda p: p.custom2)
    custom2_hi: float = param(16.0, label="   To (Hz)", min=0.0, decimals=2, hidden=True, show=lambda p: p.custom2)


STANDARD_KEYS = ["delta", "theta", "alpha", "beta", "gamma", "high_gamma"]
CUSTOM_KEYS = ["custom1", "custom2"]
BAND_KEYS = STANDARD_KEYS + CUSTOM_KEYS


def band_name(p, key: str) -> str:
    """Display name of band `key` ("Alpha", or a custom band's own name)."""
    if key in CUSTOM_KEYS:
        return str(getattr(p, f"{key}_name")).strip() or key.replace("custom", "Custom ")
    return BANDS[STANDARD_KEYS.index(key)][0]


def chosen_bands(p, check: bool = True, hint: str = "Edit… → bands") -> list[tuple[str, float, float]]:
    """[(name, from Hz, to Hz)] of the ticked bands, in the form's order. With `check`, raises a
    readable ValueError for no band or an edge pair that is the wrong way round (`hint` says where
    the bands are edited)."""
    out = [(band_name(p, key), float(getattr(p, f"{key}_lo")), float(getattr(p, f"{key}_hi")))
           for key in BAND_KEYS if getattr(p, key)]
    if check:
        if not out:
            raise ValueError(f"Tick at least one frequency band ({hint}).")
        for name, lo, hi in out:
            if not hi > lo:
                raise ValueError(f"Band {name}: 'to' ({hi:g} Hz) must be above 'from' ({lo:g} Hz).")
    return out


def bands_text(p) -> str:
    """Short text of the ticked bands for the block face ("Delta 0.5–4, Theta 4–8, …")."""
    bands = chosen_bands(p, check=False)
    if not bands:
        return "none"
    if [b[0] for b in bands] == [b[0] for b in BANDS] and \
            all((lo, hi) == (float(d[1]), float(d[2])) for (_, lo, hi), d in zip(bands, BANDS)):
        return "standard (Delta … High Gamma)"
    return ", ".join(f"{n} {lo:g}–{hi:g}" for n, lo, hi in bands)
