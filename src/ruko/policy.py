"""When to speak, given how long the caller has been silent and how finished they sound."""

from dataclasses import asdict, dataclass
from itertools import product

import numpy as np

from ruko.audio import CHUNK, SAMPLE_RATE

LATE_SCALE_MS = 2_000  # a reply this late earns nothing
MAX_WAIT_MS = 1_500  # no policy waits longer, so traces can stop here


MIN_SILENCE_MS = 100  # shorter gaps are normal articulation, so detectors are not asked
SMOOTHING = 3  # estimates averaged within one silence


def log_odds(p):
    """Spreads out probabilities near 0 and 1, where detectors differ most."""
    p = np.clip(p, 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


@dataclass(frozen=True)
class Policy:
    """Speak once the caller's score clears a bar that moves linearly as the silence grows.

    The score is the mean log-odds of "finished" over the last few estimates. The bar is `start`
    at `min_wait` ms and `stop` at `max_wait` ms, where the policy always speaks.
    """

    start: float
    stop: float
    min_wait: int
    max_wait: int

    def bar(self, silence_ms):
        progress = (silence_ms - self.min_wait) / max(1, self.max_wait - self.min_wait)
        return self.start + (self.stop - self.start) * np.clip(progress, 0, 1)

    def speaks(self, silence_ms, score):
        confident = (silence_ms >= self.min_wait) & (score >= self.bar(silence_ms))
        return (silence_ms >= self.max_wait) | confident


def silence_timer(wait_ms: int) -> Policy:
    """The industry default: ignore the detector and reply after a fixed silence."""
    return Policy(start=100, stop=100, min_wait=wait_ms, max_wait=wait_ms)


COMMON_TIMER = silence_timer(500)  # a typical voice agent setting
TIMERS = [silence_timer(ms) for ms in range(200, MAX_WAIT_MS + 1, 100)]
SCHEDULES = [
    Policy(start, stop, min_wait, max_wait)
    for start, stop, min_wait, max_wait in product(
        range(-1, 10),
        range(-2, 9),
        (100, 200, 300, 400, 500, 600, 700),
        (1_000, 1_200, 1_500),
    )
    if stop <= start
]


@dataclass(frozen=True)
class Traces:
    """What a detector reported at every 100 ms step, padded to (episodes, steps).

    `silence` is -1 before the caller speaks and after the trace ends.
    """

    silence: np.ndarray
    p_finished: np.ndarray
    end: np.ndarray  # true end of turn, in samples
    speaker: np.ndarray
    language: np.ndarray

    def scores(self) -> np.ndarray:
        """Mean log-odds over the last `SMOOTHING` estimates of the current silence."""
        asked = self.silence >= MIN_SILENCE_MS
        values = np.where(asked, log_odds(self.p_finished), 0)
        total, count, unbroken = values.copy(), asked.astype(int), asked.copy()
        for back in range(1, SMOOTHING):
            unbroken[:, back:] &= asked[:, :-back]
            unbroken[:, :back] = False
            total[:, back:] += np.where(unbroken[:, back:], values[:, :-back], 0)
            count += unbroken
        return total / np.maximum(count, 1)

    def __getitem__(self, index) -> "Traces":
        return Traces(**{k: v[index] for k, v in vars(self).items()})


@dataclass(frozen=True)
class Outcome:
    """Per-episode results of running one policy."""

    reward: np.ndarray
    cut_in: np.ndarray
    latency_ms: np.ndarray  # NaN when the agent cut in or never replied

    def summary(self) -> dict[str, float]:
        replied = self.latency_ms[~np.isnan(self.latency_ms)]
        return {
            "reward": float(self.reward.mean()),
            "cut_in": float(self.cut_in.mean()),
            "within_320ms": float((self.latency_ms <= 320).mean()),
            "median_latency_ms": float(np.median(replied)) if len(replied) else float("nan"),
        }


def simulate(traces: Traces, policy: Policy, scores: np.ndarray | None = None) -> Outcome:
    """Score a policy: -1 for cutting in, 1 for an instant reply decaying to 0 at 2 s."""
    fires = policy.speaks(traces.silence, traces.scores() if scores is None else scores)
    spoke = fires.any(1)
    at = (fires.argmax(1) + 1) * CHUNK
    cut_in = spoke & (at < traces.end)
    latency = np.where(spoke & ~cut_in, (at - traces.end) * 1000 / SAMPLE_RATE, np.nan)
    reward = np.where(cut_in, -1.0, np.nan_to_num(np.maximum(0, 1 - latency / LATE_SCALE_MS)))
    return Outcome(reward, cut_in, latency)


def tune(traces: Traces, candidates: list[Policy], cut_in_budget: float = 1.0) -> Policy:
    """The best-reward policy whose cut-in rate stays within budget."""
    scores = traces.scores()
    scored = [(simulate(traces, p, scores), p) for p in candidates]
    allowed = [(o, p) for o, p in scored if o.cut_in.mean() <= cut_in_budget]
    if not allowed:
        raise ValueError(f"no policy keeps cut-ins at or below {cut_in_budget:.0%}")
    return max(allowed, key=lambda pair: pair[0].reward.mean())[1]


def bootstrap(values: np.ndarray, speakers: np.ndarray, rounds: int = 2_000) -> tuple[float, float]:
    """95% interval of the mean, resampling speakers because one caller's turns are correlated."""
    _, group = np.unique(speakers, return_inverse=True)
    totals, counts = np.bincount(group, values), np.bincount(group)
    picks = np.random.default_rng(0).integers(len(totals), size=(rounds, len(totals)))
    means = totals[picks].sum(1) / counts[picks].sum(1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def to_dict(policy: Policy) -> dict:
    return asdict(policy)
