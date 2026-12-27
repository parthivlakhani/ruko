"""Real Indian phone calls, unpacked into one memory-mapped file so training fits in little RAM."""

import io
import json
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

from ruko.audio import SAMPLE_RATE

HF = "https://huggingface.co"
DATASET = f"{HF}/datasets/altslate/indic-call-turn-taking-env/resolve/main/data"
ALTSLATE, PIPECAT = f"{HF}/altslate", f"{HF}/pipecat-ai"
SOURCES = {
    "data/raw/train.parquet": f"{DATASET}/train.parquet",
    "data/raw/eval.parquet": f"{DATASET}/eval.parquet",
    "models/stream-vad-small.onnx": (
        f"{ALTSLATE}/stream-vad-small/resolve/main/stream-vad-small.onnx"
    ),
    "models/altslate-turn-small-int8.onnx": (
        f"{ALTSLATE}/indic-call-turn-detector-small/resolve/main/model-int8.onnx"
    ),
    "models/smart-turn-v3.2-gpu.onnx": (
        f"{PIPECAT}/smart-turn-v3/resolve/main/smart-turn-v3.2-gpu.onnx"
    ),
}

FRAME = SAMPLE_RATE // 100  # 10 ms
MIN_PAUSE_FRAMES = 10  # shorter gaps are part of normal articulation


@dataclass(frozen=True)
class Episode:
    """One caller turn followed by 2 s of background. All positions are in samples."""

    id: str
    language: str
    speaker: str
    offset: int  # where the audio starts in the shared file
    length: int
    end: int  # last speech sample: the earliest moment a reply is not a cut-in
    pauses: list[tuple[int, int]]  # silences inside the turn


def fetch(root: Path) -> None:
    for name, url in SOURCES.items():
        target = root / name
        if target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {name}")
        partial = target.with_suffix(".part")
        urllib.request.urlretrieve(url, partial)
        partial.rename(target)


def find_pauses(audio: np.ndarray, end: int) -> list[tuple[int, int]]:
    """Silences of 100 ms or more before `end`, by the dataset's own energy rule (peak - 35 dB)."""
    n = end // FRAME
    energy = 10 * np.log10(np.square(audio[: n * FRAME].reshape(n, FRAME)).mean(1) + 1e-10)
    silent = np.concatenate([[False], energy <= energy.max() - 35, [False]])
    edges = np.flatnonzero(silent[1:] != silent[:-1]).reshape(-1, 2)
    return [
        (int(a) * FRAME, int(b) * FRAME)
        for a, b in edges
        if b - a >= MIN_PAUSE_FRAMES and a > 0 and b < n
    ]


def prepare(root: Path) -> None:
    """Unpack the parquet files into `data/<split>.pcm` (int16) and `data/<split>.json`."""
    for split in ("train", "eval"):
        episodes, offset = [], 0
        table = pq.ParquetFile(root / f"data/raw/{split}.parquet")
        with open(root / f"data/{split}.pcm", "wb") as pcm:
            for batch in table.iter_batches(batch_size=32):
                for row in batch.to_pylist():
                    audio, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="int16")
                    if rate != SAMPLE_RATE:
                        raise ValueError(f"{row['id']}: expected {SAMPLE_RATE} Hz, got {rate}")
                    end = row["end_sample"]
                    pauses = find_pauses(to_float(audio), end)
                    episodes.append(
                        Episode(
                            row["id"], row["language"], row["speaker_id"],
                            offset, len(audio), end, pauses,
                        )
                    )  # fmt: skip
                    pcm.write(audio.tobytes())
                    offset += len(audio)
        (root / f"data/{split}.json").write_text(json.dumps([asdict(e) for e in episodes]))
        print(f"{split}: {len(episodes)} episodes, {offset / SAMPLE_RATE / 3600:.1f} h")


def to_float(audio: np.ndarray) -> np.ndarray:
    return audio.astype(np.float32) / 32768


class Corpus:
    """Episodes of one split. `split` is "train", "val" (held-out train speakers) or "eval"."""

    VAL_FRACTION = 0.2

    def __init__(self, root: Path, split: str):
        source = "eval" if split == "eval" else "train"
        raw = json.loads((root / f"data/{source}.json").read_text())
        episodes = [Episode(**{**e, "pauses": [tuple(p) for p in e["pauses"]]}) for e in raw]
        if source == "train":
            held_out = self._held_out_speakers(episodes)
            episodes = [e for e in episodes if (e.speaker in held_out) == (split == "val")]
        self.episodes = episodes
        self._pcm = np.memmap(root / f"data/{source}.pcm", dtype=np.int16, mode="r")

    @classmethod
    def _held_out_speakers(cls, episodes: list[Episode]) -> set[str]:
        speakers = sorted({e.speaker for e in episodes})
        np.random.default_rng(0).shuffle(speakers)
        return set(speakers[: int(len(speakers) * cls.VAL_FRACTION)])

    def __len__(self) -> int:
        return len(self.episodes)

    def audio(self, episode: Episode, start: int = 0, stop: int | None = None) -> np.ndarray:
        stop = episode.length if stop is None else stop
        return to_float(self._pcm[episode.offset + start : episode.offset + stop])
