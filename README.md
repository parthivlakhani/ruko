# Ruko

Ruko ("wait" in Hindi) tells a voice agent whether a caller has **finished talking or just paused**. It is trained and tested on real Indian phone calls in Hindi, Bengali, Marathi, Tamil, Telugu and Kannada.

![A silence timer talks over a paused caller; Ruko waits](docs/demo.png)

## Results

1,051 test calls, each with at least one tempting mid-turn pause. No test caller appears in training or tuning.

| System | Talks over the caller | Median delay | Score (95% CI) | Time per decision |
|---|---|---|---|---|
| 0.5 s silence timer | 59.7% | 0.59 s | −0.32 (−0.38 to −0.27) | – |
| Silence timer, tuned | 5.8% | 1.17 s | +0.32 (+0.30 to +0.34) | – |
| Smart Turn v3.2, tuned | 4.9% | 1.21 s | +0.32 (+0.30 to +0.34) | 95 ms |
| AltSlate small, tuned | 8.8% | 0.93 s | +0.42 (+0.39 to +0.46) | 135 ms |
| **Ruko** | **4.8%** | **1.03 s** | **+0.42 (+0.40 to +0.45)** | **31 ms** |

Score: 1 for an instant reply, falling to 0 at 2 s, and −1 for talking over the caller. Time is the median on one thread of a Ryzen 5 5600H. Ruko clearly beats the timers and Smart Turn. It ties with AltSlate (whose own best published score is +0.41) at under a quarter of the compute time. Full numbers are in [results.json](results/results.json).

When tuned to keep cut-ins under 3%, Ruko scores +0.415 and AltSlate +0.392. Treat that gap with care: AltSlate's model was trained on calls I used for tuning, which can skew its settings.

## Run it

Needs [uv](https://docs.astral.sh/uv/) and about 2 GB of disk.

```sh
uv sync --extra demo
uv run ruko prepare   # download the calls and comparison models
uv run ruko demo      # http://localhost:8000
```

In your own agent:

```python
from pathlib import Path
from ruko.runtime import TurnTaker

taker = TurnTaker.load(Path("."))
for chunk in microphone:  # 100 ms of 16 kHz mono float32
    if taker.push(chunk).speak:
        reply()
        taker.reset()
```

## How it works

1. A small voice detector measures how long the caller has been silent.
2. From 100 ms of silence, an 8M-parameter model hears the last 4 s and estimates whether they have finished. It is Smart Turn v3.2 (Whisper-tiny), fine-tuned on 2,671 calls. While training, it also learns to predict when the caller will speak again, as in [Next-Turn](https://arxiv.org/abs/2606.18094).
3. The agent replies when the average of the last three estimates clears a bar, or after 1.5 s.

Reproduce everything with `uv sync --all-extras`, then `uv run ruko train`, `export`, `trace` and `report`. Training took about an hour on a laptop CPU.

## Limits

- **One second is still slow.** Replying in about 300 ms without cutting in remains unsolved here.
- **"Finished" is a proxy.** It means the end of a recorded utterance. The dataset's authors estimate about 15% of these are really mid-thought.
- **Caller audio only.** It has not learned to talk through a "haan" or "achha".
- **The test set was scored twice.** An earlier reply rule got +0.375. The final one was chosen on separate tuning callers only.
- **A shortcut was left out.** Time since the call started improved the tuning score, but only because every turn in this dataset lasts 3–15 s.
- **Not isolated:** the effect of the "when will they speak again" training task.

## Credits

Calls: [indic-call-turn-taking-env](https://huggingface.co/datasets/altslate/indic-call-turn-taking-env) by AltSlate Labs, from AI4Bharat's IndicVoices (CC BY 4.0). Voice detector: [stream-vad-small](https://huggingface.co/altslate/stream-vad-small) (Apache 2.0). Base model: [Smart Turn](https://github.com/pipecat-ai/smart-turn) ([BSD 2-Clause](LICENSE-smart-turn)). Ruko's code is [MIT](LICENSE).
