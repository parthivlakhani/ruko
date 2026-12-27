from types import SimpleNamespace

import numpy as np
import pytest

from ruko.audio import CHUNK, SAMPLE_RATE, WINDOW, fit_window, log_mel
from ruko.data import find_pauses
from ruko.policy import (
    SCHEDULES,
    Policy,
    Traces,
    bootstrap,
    log_odds,
    silence_timer,
    simulate,
    tune,
)
from ruko.runtime import TurnTaker


def make_traces(silence, p_finished, end_ms):
    n = len(silence)
    return Traces(
        np.array(silence),
        np.array(p_finished, dtype=float),
        np.array(end_ms) * SAMPLE_RATE // 1000,
        np.array([f"s{i}" for i in range(n)]),
        np.array(["hi"] * n),
    )


@pytest.fixture
def one_pause():
    """Speech, a 300 ms pause at 100 ms, speech again, then the turn ends at 500 ms."""
    silence = [[0, 100, 200, 300, 0, 100, 200, 300, 400, 500]]
    p_finished = [[0, 0.2, 0.3, 0.4, 0, 0.9, 0.9, 0.9, 0.9, 0.9]]
    return make_traces(silence, p_finished, [500])


def test_window_keeps_newest_audio_at_the_end():
    short = fit_window(np.ones(10))
    assert len(short) == WINDOW and short[-10:].all() and not short[:-10].any()
    assert fit_window(np.arange(WINDOW + 5))[-1] == WINDOW + 4


def test_log_mel_shape_and_pitch():
    t = np.arange(WINDOW) / SAMPLE_RATE
    low, high = log_mel(np.sin(2 * np.pi * 300 * t)), log_mel(np.sin(2 * np.pi * 3000 * t))
    assert low.shape == (80, 400)
    assert low.mean(1).argmax() < high.mean(1).argmax()


def test_find_pauses_ignores_short_gaps():
    speech = np.random.default_rng(0).normal(0, 0.1, SAMPLE_RATE)
    speech[1_600:4_800] = 0  # 200 ms pause
    speech[8_000:8_800] = 0  # 50 ms gap
    assert find_pauses(speech, len(speech)) == [(1_600, 4_800)]


def test_short_timer_cuts_in_and_long_timer_waits(one_pause):
    eager, patient = (simulate(one_pause, silence_timer(ms)) for ms in (200, 400))
    assert eager.cut_in[0] and eager.reward[0] == -1
    assert not patient.cut_in[0]
    assert patient.latency_ms[0] == 400
    assert patient.reward[0] == pytest.approx(0.8)


def test_confident_detector_beats_the_timer(one_pause):
    outcome = simulate(one_pause, Policy(1, 1, 100, 1_000))
    assert outcome.latency_ms[0] == 100


def test_never_speaking_earns_nothing():
    outcome = simulate(make_traces([[0, 100]], [[0, 0]], [100]), silence_timer(1_000))
    assert outcome.reward[0] == 0 and np.isnan(outcome.latency_ms[0])


def test_bar_falls_as_silence_grows():
    policy = Policy(4, 0, 200, 1_200)
    assert not policy.speaks(100, 9)
    assert not policy.speaks(300, 1)
    assert policy.speaks(1_000, 1)
    assert policy.speaks(1_200, -9)


def test_scores_average_only_within_one_silence(one_pause):
    scores = one_pause.scores()[0]
    assert scores[3] == pytest.approx(log_odds(np.array([0.2, 0.3, 0.4])).mean())
    assert scores[5] == pytest.approx(log_odds(0.9))  # nothing carried over from the first pause


def test_live_agent_matches_the_simulation(monkeypatch):
    """The policy tuned offline must behave identically when embedded in an agent."""
    rng = np.random.default_rng(0)
    silence = np.array([0, 0, 100, 200, 0, 50, 100, 200, 300, 400, 500, 600])
    monkeypatch.setattr("ruko.runtime.onnx_session", lambda path: None)
    for _ in range(200):
        p_finished = rng.uniform(size=len(silence))
        policy = Policy(*sorted(rng.uniform(-2, 2, 2), reverse=True), 200, 600)
        estimates = iter(p_finished[silence >= 100])
        taker = TurnTaker(lambda audio, it=estimates: next(it), None, policy)
        ticks = iter(silence)
        taker._vad = SimpleNamespace(push=lambda chunk, it=ticks: int(next(it)))
        live = [taker.push(np.zeros(CHUNK)).speak for _ in silence]
        traces = make_traces([silence], [p_finished], [0])
        offline = policy.speaks(traces.silence, traces.scores())[0]
        assert live == offline.tolist()


def test_tune_respects_the_cut_in_budget(one_pause):
    assert not simulate(one_pause, tune(one_pause, SCHEDULES, 0.0)).cut_in.any()
    with pytest.raises(ValueError, match="no policy"):
        tune(one_pause, [silence_timer(200)], 0.0)


def test_bootstrap_interval_contains_the_mean():
    values = np.random.default_rng(0).normal(0.4, 0.1, 200)
    low, high = bootstrap(values, np.repeat(np.arange(50), 4))
    assert low < values.mean() < high
