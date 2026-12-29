# Ruko

**Knows when a caller has finished speaking, and when they have only paused.**

Voice agents often wait for a short silence, then talk over people who were still thinking. Ruko ("wait" in Hindi) listens to how the caller sounds instead. It is trained and tested on real Indian phone calls in Hindi, Bengali, Marathi, Tamil, Telugu and Kannada.

![A silence timer talks over a paused caller; Ruko waits](docs/demo.png)

## Results

1,051 test calls from callers it never heard in training:

| System | Talks over the caller | Median delay | Score | Time per decision |
|---|---|---|---|---|
| 0.5 s silence timer | 59.7% | 0.59 s | −0.32 | – |
| Silence timer, tuned | 5.8% | 1.17 s | +0.32 | – |
| Smart Turn v3.2, tuned | 4.9% | 1.21 s | +0.32 | 95 ms |
| AltSlate small, tuned | 8.8% | 0.93 s | +0.42 | 135 ms |
| **Ruko** | **4.8%** | **1.03 s** | **+0.42** | **31 ms** |

A fast reply scores up to 1, and talking over the caller scores −1. Ruko ties with AltSlate at under a quarter of the compute, on one laptop CPU thread. [Full results, with confidence intervals](results/results.json).

## Try it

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

1. A small voice detector notices when the caller goes silent.
2. An 8M-parameter audio model hears the last 4 s and estimates whether they have finished. It is Smart Turn v3.2, fine-tuned on 2,671 calls.
3. The agent replies when the average of the last three estimates is high enough, or after 1.5 s of silence.

To retrain it, run `uv sync --all-extras`, then `uv run ruko train`, `export`, `trace` and `report`.

## Limits

- A one-second reply is still slower than a person.
- It uses sound only, not words, and does not handle a "haan" spoken over the agent.
- "Finished" means the end of a recorded utterance. The dataset's authors estimate that about 15% of these are really mid-thought.
- The test set was scored twice. The first reply rule got +0.375; the final one was chosen on separate tuning callers.

## Credits

Calls: [AltSlate Labs](https://huggingface.co/datasets/altslate/indic-call-turn-taking-env), from AI4Bharat's IndicVoices (CC BY 4.0). Voice detector: [stream-vad-small](https://huggingface.co/altslate/stream-vad-small) (Apache 2.0). Base model: [Smart Turn](https://github.com/pipecat-ai/smart-turn) ([BSD 2-Clause](LICENSE-smart-turn)). Training idea: [Next-Turn](https://arxiv.org/abs/2606.18094). Ruko's code: [MIT](LICENSE).
