import numpy as np

from ruko.audio import CHUNK
from ruko.demo import Duel
from ruko.runtime import Step


class ScriptedTaker:
    def __init__(self, steps):
        self._steps = iter(steps)

    def push(self, chunk):
        return next(self._steps)


def run(steps):
    duel = Duel(ScriptedTaker(steps))
    return [duel.push(np.zeros(CHUNK)) for _ in steps]


def test_each_agent_replies_once_per_silence():
    silence = [Step(ms, 0.9, ms >= 200) for ms in range(100, 900, 100)]
    out = run([Step(None, None, False), Step(0, None, False), *silence])
    assert [i for i, s in enumerate(out) if s["ruko_replies"]] == [3]
    assert [i for i, s in enumerate(out) if s["timer_replies"]] == [6]


def test_speech_rearms_both_agents():
    turn = [Step(0, None, False), Step(500, 0.9, True)]
    out = run(turn + turn)
    assert sum(s["ruko_replies"] for s in out) == 2
    assert sum(s["timer_replies"] for s in out) == 2
