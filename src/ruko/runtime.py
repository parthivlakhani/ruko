"""What you embed in a voice agent: push 100 ms chunks, get told when to speak."""

import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ruko.audio import CHUNK, HOP, MAX_WINDOW, SilenceTracker, log_mel, onnx_session
from ruko.policy import MIN_SILENCE_MS, SMOOTHING, Policy, log_odds


class Detector:
    """Any ONNX model that maps Whisper features of recent audio to P(finished)."""

    def __init__(self, path: Path, threads: int = 1):
        self._session = onnx_session(path, threads)
        self._input = self._session.get_inputs()[0]
        frames = self._input.shape[-1]
        self._window = frames * HOP if isinstance(frames, int) else MAX_WINDOW

    def __call__(self, audio: np.ndarray) -> float:
        mel = log_mel(audio, self._window)[None]
        return float(self._session.run(None, {self._input.name: mel})[0].item())


@dataclass(frozen=True)
class Step:
    silence_ms: int | None  # None until the caller first speaks
    p_finished: float | None  # None when the caller is talking
    speak: bool


class TurnTaker:
    """Tracks one caller turn. Call `reset` once the agent has replied."""

    def __init__(self, detector: Detector, vad_path: Path, policy: Policy):
        self._detector, self._policy = detector, policy
        self._vad_session = onnx_session(vad_path)
        self.reset()

    @classmethod
    def load(cls, root: Path, profile: str = "balanced") -> "TurnTaker":
        policy = json.loads((root / "models/ruko.json").read_text())[profile]
        return cls(
            Detector(root / "models/ruko.onnx"),
            root / "models/stream-vad-small.onnx",
            Policy(**policy),
        )

    def reset(self) -> None:
        self._vad = SilenceTracker(self._vad_session)
        self._audio: deque[np.ndarray] = deque(maxlen=MAX_WINDOW // CHUNK)
        self._estimates: deque[float] = deque(maxlen=SMOOTHING)

    def push(self, chunk: np.ndarray) -> Step:
        """Feed the next 100 ms of 16 kHz mono float audio."""
        if chunk.shape != (CHUNK,):
            raise ValueError(f"expected {CHUNK} samples, got shape {chunk.shape}")
        self._audio.append(chunk)
        silence = self._vad.push(chunk)
        if silence is None or silence < MIN_SILENCE_MS:
            self._estimates.clear()
            return Step(silence, None, False)
        p_finished = self._detector(np.concatenate(self._audio))
        self._estimates.append(log_odds(p_finished))
        score = np.mean(self._estimates)
        return Step(silence, p_finished, bool(self._policy.speaks(silence, score)))
