"""Analysis: the time–frequency methods offered by the Spectral analysis and the Epoch time-frequency
block, in one place.

  STFT            short-time Fourier transform: one Hann / Tukey window sliding along the signal.
                  Same frequency resolution at every frequency (fs / window samples).
  Morlet wavelet  convolution with complex Morlet wavelets (nims/modlib/internal/spectral/wavelet.py):
                  frequencies chosen freely (often log-spaced), resolution set by the cycles.
  Multitaper      sliding windows with several DPSS tapers averaged (multitaper.py): a smoother,
                  less noisy estimate with wider frequency peaks.

`signal_tfr` computes the spectrogram of some rows of a continuous SignalData with the chosen method.
"""
from __future__ import annotations

from nims.framework.datatype import SignalData, SpectrogramData

STFT, WAVELET, MULTITAPER = "STFT", "Morlet wavelet", "Multitaper"
METHODS = [STFT, WAVELET, MULTITAPER]


def signal_tfr(x: SignalData, rows: list[int], method: str, *, window: int = 256, overlap: float = 50.0,
               nw: float = 3.0, tapers: int = 0, freqs=None, cycles=7.0, step_s: float = 0.01,
               step: dict | None = None) -> SpectrogramData:
    """Spectrogram of `rows` with `method` (STFT = legacy scipy.signal.spectrogram)."""
    step = step or {"op": "Spectrogram", "method": method}
    if method == WAVELET:
        from nims.modlib.internal.spectral.wavelet import wavelet_signal_spectrogram
        return wavelet_signal_spectrogram(x, rows, freqs, cycles, step_s, step)
    if method == MULTITAPER:
        from nims.modlib.internal.spectral.multitaper import multitaper_spectrogram
        return multitaper_spectrogram(x, rows, window, overlap, nw, tapers, step)
    if method != STFT:
        raise ValueError(f"Unknown time-frequency method {method!r} (use {', '.join(METHODS)}).")
    from nims.modlib.internal.spectral.spectrogram import compute_spectrogram
    return compute_spectrogram(x, rows, window, overlap, step)
