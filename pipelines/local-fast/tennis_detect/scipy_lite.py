"""Exact, light-weight stand-ins for the three scipy.signal functions the pipeline uses.

Importing scipy.signal costs ~0.8 s (it pulls in scipy.stats, linalg, special ...), and that
import sat on the sound worker's critical path. These functions reproduce SciPy 1.17's code
paths for exactly the arguments the pipeline passes, call the same compiled kernels
(scipy.fft, _peak_finding_utils, _upfirdn_apply) and take the window / FIR taps from SciPy
itself, cached in models/scipy_lite.npz. Anything else falls back to scipy.signal.
tests/test_scipy_lite.py checks bit-for-bit equality on random signals and on the clip.
"""

import importlib.machinery
import importlib.util
import math
import os
from pathlib import Path

import numpy as np

_DIR = None
_CACHE = Path(__file__).resolve().parents[3] / "models" / "scipy_lite.npz"
_consts = None
_ext = {}


def _scipy_signal_dir():
    import scipy

    return Path(scipy.__file__).parent / "signal"


def _extension(name):
    if name not in _ext:
        path = next(_scipy_signal_dir().glob(name + ".*.so"))
        loader = importlib.machinery.ExtensionFileLoader(name, str(path))
        spec = importlib.util.spec_from_file_location(name, str(path), loader=loader)
        mod = importlib.util.module_from_spec(spec)
        loader.exec_module(mod)
        _ext[name] = mod
    return _ext[name]


def _constants():
    global _consts
    if _consts is None:
        _consts = dict(np.load(_CACHE)) if _CACHE.is_file() else {}
    return _consts


def build_constants(nperseg_list=(720,), ratios=((16000, 24000),)):
    """Write the window and FIR taps computed by SciPy itself (run once at install)."""
    from scipy.signal import firwin, get_window

    out = {}
    for n in nperseg_list:
        out[f"hann_periodic_{n}"] = get_window("hann_periodic", n)
    for up, down in ratios:
        g = math.gcd(up, down)
        u, d = up // g, down // g
        m = max(u, d)
        out[f"firwin_{u}_{d}"] = firwin(2 * 10 * m + 1, 1.0 / m, window=("kaiser", 5.0))
    np.savez(_CACHE, **out)
    global _consts
    _consts = None


def stft(x, fs, nperseg, noverlap):
    """scipy.signal.stft(x, fs, nperseg=nperseg, noverlap=noverlap) for real 1-D x."""
    key = f"hann_periodic_{int(nperseg)}"
    x = np.asarray(x)
    if key not in _constants() or x.ndim != 1 or np.iscomplexobj(x) or nperseg > len(x) \
            or not len(x) or os.environ.get("TENNIS_REAL_SCIPY") == "1":
        from scipy import signal

        return signal.stft(x, fs, nperseg=nperseg, noverlap=noverlap)
    from scipy import fft as sp_fft

    nperseg, noverlap = int(nperseg), int(noverlap)
    outdtype = np.result_type(x, np.complex64)
    win = _constants()[key]
    nfft, nstep = nperseg, nperseg - noverlap
    zeros = np.zeros(nperseg // 2, dtype=x.dtype)
    x = np.concatenate((zeros, x, zeros), axis=-1)
    nadd = (-(x.shape[-1] - nperseg) % nstep) % nperseg
    x = np.concatenate((x, np.zeros([nadd])), axis=-1)
    if np.result_type(win, np.complex64) != outdtype:
        win = win.astype(outdtype)
    scale = np.sqrt(1.0 / win.sum() ** 2)
    freqs = sp_fft.rfftfreq(nfft, 1 / fs)
    result = np.lib.stride_tricks.sliding_window_view(x, window_shape=nperseg, axis=-1, writeable=True)
    result = result[..., 0::nstep, :]
    result = win * result
    result = result.real
    result = sp_fft.rfft(result, n=nfft)
    result *= scale
    time = np.arange(nperseg / 2, x.shape[-1] - nperseg / 2 + 1, nperseg - noverlap) / float(fs)
    time -= (nperseg / 2) / fs
    result = result.astype(outdtype)
    result = np.moveaxis(result, -1, -2)
    return freqs, time, result


def find_peaks(x, distance, height):
    """scipy.signal.find_peaks(x, distance=distance, height=scalar)[0]."""
    if os.environ.get("TENNIS_REAL_SCIPY") == "1" or np.ndim(height) != 0:
        from scipy import signal

        return signal.find_peaks(x, distance=distance, height=height)[0]
    u = _extension("_peak_finding_utils")
    x = np.asarray(x, order="C", dtype=np.float64)
    if x.ndim != 1:
        raise ValueError("x must be 1-D")
    if distance < 1:
        raise ValueError("distance must be >= 1")
    peaks, _, _ = u._local_maxima_1d(x)
    peaks = peaks[height <= x[peaks]]
    keep = u._select_by_peak_distance(peaks, x[peaks], distance)
    return peaks[keep]


def resample_poly(x, up, down):
    """scipy.signal.resample_poly(x, up, down) for real 1-D float x, default kaiser window."""
    g = math.gcd(up, down)
    up, down = up // g, down // g
    key = f"firwin_{up}_{down}"
    x = np.asarray(x)
    if key not in _constants() or x.ndim != 1 or x.dtype.kind != "f" \
            or os.environ.get("TENNIS_REAL_SCIPY") == "1":
        from scipy import signal

        return signal.resample_poly(x, up, down)
    if up == down == 1:
        return x.copy()
    a = _extension("_upfirdn_apply")
    n_in = x.shape[0]
    n_out = n_in * up
    n_out = n_out // down + bool(n_out % down)
    half_len = 10 * max(up, down)
    h = np.asarray(_constants()[key], dtype=x.dtype).copy()
    h *= up
    n_pre_pad = down - half_len % down
    n_post_pad = 0
    n_pre_remove = (half_len + n_pre_pad) // down
    while a._output_len(h.shape[0] + n_pre_pad + n_post_pad, n_in, up, down) < n_out + n_pre_remove:
        n_post_pad += 1
    h = np.concatenate((np.zeros(n_pre_pad, dtype=h.dtype), h, np.zeros(n_post_pad, dtype=h.dtype)))
    # _UpFIRDn
    out_type = np.result_type(h.dtype, x.dtype, np.float32)
    h = np.asarray(h, out_type)
    padlen = len(h) + -len(h) % up
    full = np.zeros(padlen, h.dtype)
    full[: len(h)] = h
    flip = np.ascontiguousarray(full.reshape(-1, up).T[:, ::-1].ravel())
    out = np.zeros(np.asarray([a._output_len(len(h), n_in, up, down)], dtype=np.int64), dtype=out_type, order="C")
    a._apply(np.asarray(x, out_type), flip, out, up, down, 0, a.mode_enum("constant"), 0)
    return out[n_pre_remove : n_pre_remove + n_out]

