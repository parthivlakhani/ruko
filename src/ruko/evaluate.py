"""Run detectors over every episode once, then compare policies on the recorded traces."""

import json
import os
from dataclasses import dataclass
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from ruko.audio import CHUNK
from ruko.data import Corpus, Episode
from ruko.policy import (
    COMMON_TIMER,
    MAX_WAIT_MS,
    SCHEDULES,
    TIMERS,
    Policy,
    Traces,
    bootstrap,
    silence_timer,
    simulate,
    to_dict,
    tune,
)
from ruko.runtime import Detector, TurnTaker


@dataclass(frozen=True)
class DetectorSpec:
    label: str
    file: str


DETECTORS = {
    "smart-turn": DetectorSpec("Smart Turn v3.2", "smart-turn-v3.2-gpu.onnx"),
    "altslate": DetectorSpec("AltSlate small", "altslate-turn-small-int8.onnx"),
    "ruko": DetectorSpec("Ruko", "ruko.onnx"),
}
# Highest cut-in rate allowed while tuning. "balanced" is free to maximise reward.
PROFILES = {"balanced": 1.0, "careful": 0.03}

_worker: tuple[Corpus, TurnTaker]


def _start_worker(root: Path, split: str, spec: DetectorSpec) -> None:
    global _worker
    detector = Detector(root / "models" / spec.file)
    vad = root / "models/stream-vad-small.onnx"
    _worker = Corpus(root, split), TurnTaker(detector, vad, silence_timer(MAX_WAIT_MS))


def _trace(index: int) -> tuple[list[int], list[float]]:
    corpus, taker = _worker
    audio = corpus.audio(corpus.episodes[index])
    taker.reset()
    silence, p_finished = [], []
    for start in range(0, len(audio) - CHUNK + 1, CHUNK):
        step = taker.push(audio[start : start + CHUNK])
        silence.append(-1 if step.silence_ms is None else step.silence_ms)
        p_finished.append(step.p_finished or 0.0)
        if step.speak:  # every policy has fired by now
            break
    return silence, p_finished


def trace_path(root: Path, name: str, split: str) -> Path:
    return root / f"data/traces/{name}-{split}.npz"


def record(root: Path, name: str, split: str, workers: int | None = None) -> None:
    """Run one detector over one split and save what it reported at each step."""
    episodes = Corpus(root, split).episodes
    workers = workers or max(1, (os.cpu_count() or 2) // 2)
    initargs = (root, split, DETECTORS[name])
    # Workers inherit this. Otherwise each one starts a NumPy thread per core.
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    with get_context("spawn").Pool(workers, _start_worker, initargs) as pool:
        rows = pool.map(_trace, range(len(episodes)), chunksize=8)

    shape = (len(rows), max(len(s) for s, _ in rows))
    silence, p_finished = np.full(shape, -1, np.int32), np.zeros(shape, np.float32)
    for i, (s, p) in enumerate(rows):
        silence[i, : len(s)], p_finished[i, : len(p)] = s, p
    path = trace_path(root, name, split)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, silence=silence, p_finished=p_finished)


def load_traces(root: Path, name: str, split: str) -> Traces:
    episodes: list[Episode] = Corpus(root, split).episodes
    with np.load(trace_path(root, name, split)) as saved:
        return Traces(
            saved["silence"],
            saved["p_finished"],
            np.array([e.end for e in episodes]),
            np.array([e.speaker for e in episodes]),
            np.array([e.language for e in episodes]),
        )


def _score(traces: Traces, policy: Policy) -> dict:
    outcome = simulate(traces, policy)
    return {
        **outcome.summary(),
        "reward_ci": bootstrap(outcome.reward, traces.speaker),
        "cut_in_ci": bootstrap(outcome.cut_in, traces.speaker),
        "policy": to_dict(policy),
    }


def report(root: Path) -> dict:
    """Tune every system on held-out training speakers, then score each once on the eval split."""
    results: dict = {"systems": {}, "by_language": {}, "ruko_vs": {}}
    available = [name for name in DETECTORS if trace_path(root, name, "eval").exists()]
    load = partial(load_traces, root)
    outcomes = {}

    def add(key: str, label: str, name: str, candidates: list[Policy]) -> None:
        val, test = load(name, "val"), load(name, "eval")
        results["systems"][key] = {"label": label}
        for profile, budget in PROFILES.items():
            policy = tune(val, candidates, budget)
            results["systems"][key][profile] = _score(test, policy)
            outcomes[key, profile] = simulate(test, policy)

    results["common_timer"] = _score(load(available[0], "eval"), COMMON_TIMER)
    add("timer", "Tuned silence timer", available[0], TIMERS)
    for name in available:
        # Timers are included so that a weak detector can always fall back to being ignored.
        add(name, DETECTORS[name].label, name, SCHEDULES + TIMERS)

    if "ruko" in available:
        test = load("ruko", "eval")
        for (key, profile), other in outcomes.items():
            if key != "ruko":
                gain = outcomes["ruko", profile].reward - other.reward
                results["ruko_vs"].setdefault(key, {})[profile] = {
                    "reward_gain": float(gain.mean()),
                    "ci": bootstrap(gain, test.speaker),
                }
        for language in np.unique(test.language):
            subset = test[test.language == language]
            policy = Policy(**results["systems"]["ruko"]["balanced"]["policy"])
            results["by_language"][str(language)] = {
                "episodes": len(subset.end), **_score(subset, policy),
            }  # fmt: skip
        profiles = {p: results["systems"]["ruko"][p]["policy"] for p in PROFILES}
        (root / "models/ruko.json").write_text(json.dumps(profiles, indent=2) + "\n")

    (root / "results").mkdir(exist_ok=True)
    (root / "results/results.json").write_text(json.dumps(results, indent=2) + "\n")
    return results


def to_markdown(results: dict) -> str:
    def row(label: str, profile: str, s: dict) -> str:
        low, high = s["reward_ci"]
        return (
            f"| {label} | {profile} | {s['reward']:+.3f} ({low:+.2f} to {high:+.2f}) "
            f"| {s['cut_in']:.1%} | {s['median_latency_ms']:.0f} ms |"
        )

    lines = [
        "| System | Profile | Reward (95% CI) | Cut-ins | Median delay |",
        "|---|---|---|---|---|",
        row("0.5 s silence timer", "fixed", results["common_timer"]),
    ]
    for system in results["systems"].values():
        lines += [row(system["label"], profile, system[profile]) for profile in PROFILES]
    return "\n".join(lines)
