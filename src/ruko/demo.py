"""Browser demo: the same caller, answered by a fixed silence timer and by Ruko."""

import io
import json
from functools import cache
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response

from ruko.audio import CHUNK, SAMPLE_RATE
from ruko.data import Corpus, to_float
from ruko.policy import COMMON_TIMER
from ruko.runtime import Step, TurnTaker

STEP_MS = CHUNK * 1000 // SAMPLE_RATE
PEAKS_PER_SECOND = 50


class Duel:
    """Runs both agents on one audio stream. Each may reply once per stretch of silence."""

    def __init__(self, taker: TurnTaker):
        self._taker = taker
        self._timer_replied = self._ruko_replied = False

    def push(self, chunk: np.ndarray) -> dict:
        step: Step = self._taker.push(chunk)
        if step.silence_ms == 0:
            self._timer_replied = self._ruko_replied = False
        silent = step.p_finished is not None
        timer = (
            silent and not self._timer_replied and bool(COMMON_TIMER.speaks(step.silence_ms, 0.0))
        )
        ruko = silent and not self._ruko_replied and step.speak
        self._timer_replied |= timer
        self._ruko_replied |= ruko
        return {
            "silence_ms": step.silence_ms,
            "p_finished": step.p_finished,
            "timer_replies": timer,
            "ruko_replies": ruko,
        }


def create_app(root: Path) -> FastAPI:
    app = FastAPI(title="Ruko demo")
    corpus = Corpus(root, "eval")
    # A fixed shuffle, so the demo shows an honest sample rather than hand-picked wins.
    order = np.random.default_rng(0).permutation(len(corpus))
    calls = {corpus.episodes[i].id: corpus.episodes[i] for i in order}

    def find(call_id: str):
        if call_id not in calls:
            raise HTTPException(404, "No such call")
        return calls[call_id]

    @app.get("/")
    def page() -> FileResponse:
        return FileResponse(Path(__file__).with_name("demo.html"))

    @app.get("/api/calls")
    def list_calls() -> dict:
        results = root / "results/results.json"
        return {
            "calls": [{"id": e.id, "language": e.language} for e in calls.values()],
            "timer_ms": COMMON_TIMER.max_wait,
            "results": json.loads(results.read_text()) if results.exists() else None,
        }

    @app.get("/api/calls/{call_id}")
    @cache
    def replay(call_id: str) -> dict:
        episode = find(call_id)
        audio = corpus.audio(episode)
        duel = Duel(TurnTaker.load(root))
        steps = [duel.push(audio[i : i + CHUNK]) for i in range(0, len(audio) - CHUNK + 1, CHUNK)]

        def first_reply(agent: str) -> int | None:
            return next(((i + 1) * STEP_MS for i, s in enumerate(steps) if s[agent]), None)

        bucket = SAMPLE_RATE // PEAKS_PER_SECOND
        peaks = np.abs(audio[: len(audio) // bucket * bucket]).reshape(-1, bucket).max(1)
        return {
            "id": episode.id,
            "language": episode.language,
            "duration_ms": episode.length * 1000 // SAMPLE_RATE,
            "end_ms": episode.end * 1000 // SAMPLE_RATE,
            "peaks": (peaks / max(peaks.max(), 1e-6)).round(3).tolist(),
            "p_finished": [s["p_finished"] for s in steps],
            "timer_ms": first_reply("timer_replies"),
            "ruko_ms": first_reply("ruko_replies"),
        }

    @app.get("/api/calls/{call_id}/audio")
    def call_audio(call_id: str) -> Response:
        wav = io.BytesIO()
        sf.write(wav, corpus.audio(find(call_id)), SAMPLE_RATE, format="WAV", subtype="PCM_16")
        return Response(wav.getvalue(), media_type="audio/wav")

    @app.websocket("/api/live")
    async def live(socket: WebSocket) -> None:
        """Receives 100 ms chunks of 16 kHz int16 audio and answers each with both decisions."""
        await socket.accept()
        duel = Duel(TurnTaker.load(root))
        try:
            while True:
                chunk = np.frombuffer(await socket.receive_bytes(), dtype=np.int16)
                if len(chunk) != CHUNK:
                    await socket.close(1003, f"Expected {CHUNK} samples per message")
                    return
                await socket.send_json(duel.push(to_float(chunk)))
        except WebSocketDisconnect:
            pass

    return app
