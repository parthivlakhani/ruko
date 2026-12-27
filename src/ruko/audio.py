"""Audio primitives: Whisper-compatible log-mel features and streaming voice activity detection."""

from functools import cache
from pathlib import Path

import numpy as np
import onnxruntime as ort

SAMPLE_RATE = 16_000
CHUNK = 1_600  # one decision every 100 ms
N_FFT, HOP, N_MELS = 400, 160, 80
WINDOW = 4 * SAMPLE_RATE  # what Ruko hears: 8 s scored no better and costs twice as much
MAX_WINDOW = 8 * SAMPLE_RATE  # what the Smart Turn family hears


@cache
def _mel_filters() -> np.ndarray:
    """Slaney-scale, area-normalised mel filterbank, shape (N_MELS, N_FFT // 2 + 1)."""
    linear_step, break_hz = 200 / 3, 1000.0
    break_mel, log_step = break_hz / linear_step, np.log(6.4) / 27

    top = SAMPLE_RATE / 2
    mels = np.linspace(0, break_mel + np.log(top / break_hz) / log_step, N_MELS + 2)
    hz = np.where(
        mels < break_mel, mels * linear_step, break_hz * np.exp(log_step * (mels - break_mel))
    )
    bins = np.linspace(0, top, N_FFT // 2 + 1)
    rising = (bins - hz[:-2, None]) / (hz[1:-1] - hz[:-2])[:, None]
    falling = (hz[2:, None] - bins) / (hz[2:] - hz[1:-1])[:, None]
    weights = np.maximum(0, np.minimum(rising, falling))
    return (weights * (2 / (hz[2:] - hz[:-2]))[:, None]).astype(np.float32)


@cache
def _hann() -> np.ndarray:
    return np.hanning(N_FFT + 1)[:-1].astype(np.float32)


def fit_window(audio: np.ndarray, window: int = WINDOW) -> np.ndarray:
    """Keep the last `window` samples, left-padded so the newest one is always at the end."""
    audio = audio[-window:]
    return np.pad(audio, (window - len(audio), 0))


def log_mel(audio: np.ndarray, window: int = WINDOW) -> np.ndarray:
    """Whisper log-mel features of recent audio, shape (80, window // HOP)."""
    x = fit_window(audio, window).astype(np.float32)
    x = (x - x.mean()) / np.sqrt(x.var() + 1e-7)
    x = np.pad(x, N_FFT // 2, mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(x, N_FFT)[::HOP][:-1]
    power = np.abs(np.fft.rfft(frames * _hann(), axis=1)) ** 2
    mel = np.log10(np.maximum(_mel_filters() @ power.T.astype(np.float32), 1e-10))
    return ((np.maximum(mel, mel.max() - 8) + 4) / 4).astype(np.float32)


def onnx_session(path: str | Path, threads: int = 1) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


class SilenceTracker:
    """Milliseconds of silence since the caller last spoke, or None before they first speak.

    Wraps AltSlate's stream-vad-small with on/off hysteresis.
    """

    ON, OFF = 0.5, 0.35
    STATE_SHAPES = {
        "ctx_audio": (1, 96),
        "ctx_c1": (1, 40, 4),
        "ctx_c2": (1, 128, 4),
        "h": (1, 1, 128),
    }

    def __init__(self, session: ort.InferenceSession):
        self._session = session
        self._state = {k: np.zeros(s, np.float32) for k, s in self.STATE_SHAPES.items()}
        self.silence_ms: int | None = None

    def push(self, chunk: np.ndarray) -> int | None:
        feeds = {"audio": chunk[None].astype(np.float32), **self._state}
        probs, *state = self._session.run(None, feeds)
        self._state = dict(zip(self.STATE_SHAPES, state, strict=True))
        for p in probs.ravel():
            if p >= self.ON:
                self.silence_ms = 0
            elif p < self.OFF and self.silence_ms is not None:
                self.silence_ms += 10
        return self.silence_ms
