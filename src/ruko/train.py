"""Fine-tune the turn detector on the moments an agent has to decide: during silence."""

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ruko.audio import SAMPLE_RATE, log_mel
from ruko.data import Corpus, Episode
from ruko.model import TurnDetector, load_smart_turn

MS = SAMPLE_RATE // 1000
MAX_RESUME = 2 * SAMPLE_RATE  # "will not speak again" is capped at 2 s, as in Next-Turn


def sample_moment(
    episode: Episode, finished: bool, rng: np.random.Generator
) -> tuple[int, int, float]:
    """Pick a silent moment as (start, stop, time until speech resumes scaled to 0..1)."""
    if finished:
        stop = episode.end + int(rng.integers(100 * MS, 1_500 * MS))
        resume = 1.0
    else:
        lengths = np.array([b - a for a, b in episode.pauses], dtype=float)
        begin, close = episode.pauses[rng.choice(len(lengths), p=lengths / lengths.sum())]
        stop = int(rng.integers(begin + 100 * MS, close + 1))
        resume = min(1.0, (close - stop) / MAX_RESUME)
    # Unfinished clips are shorter by construction. Trimming the start at random stops the model
    # from leaning on duration alone.
    room = stop - 1_500 * MS
    start = int(rng.integers(room)) if room > 0 and rng.random() < 0.5 else 0
    return start, stop, resume


def make_batch(corpus: Corpus, items: list[tuple[Episode, bool]], rng: np.random.Generator):
    mels, finished, resume = [], [], []
    for episode, is_finished in items:
        start, stop, wait = sample_moment(episode, is_finished, rng)
        audio = corpus.audio(episode, start, stop) * 10 ** rng.uniform(-0.5, 0.3)
        mels.append(log_mel(np.clip(audio, -1, 1)))
        finished.append(float(is_finished))
        resume.append(wait)
    return torch.from_numpy(np.stack(mels)), torch.tensor(finished), torch.tensor(resume).float()


def balanced_items(corpus: Corpus) -> list[tuple[Episode, bool]]:
    return [(e, label) for e in corpus.episodes if e.pauses for label in (True, False)]


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Chance that a finished turn scores above an unfinished one, counting ties as half."""
    positive, negative = scores[labels == 1], np.sort(scores[labels == 0])
    below = np.searchsorted(negative, positive, "left")
    not_above = np.searchsorted(negative, positive, "right")
    return float((below + not_above).mean() / (2 * len(negative)))


@torch.inference_mode()
def validate(model: TurnDetector, corpus: Corpus, batch_size: int = 32) -> float:
    model.eval()
    rng, items = np.random.default_rng(0), balanced_items(corpus)  # same moments every epoch
    scores, labels = [], []
    for i in range(0, len(items), batch_size):
        mel, finished, _ = make_batch(corpus, items[i : i + batch_size], rng)
        scores.append(model(mel)[0].numpy())
        labels.append(finished.numpy())
    return auc(np.concatenate(scores), np.concatenate(labels))


def train(
    root: Path,
    checkpoint: Path,
    epochs: int = 6,
    batch_size: int = 32,
    learning_rate: float = 1e-4,
    resume_weight: float = 1.0,
    seed: int = 0,
    threads: int = 4,
) -> None:
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    corpus, held_out = Corpus(root, "train"), Corpus(root, "val")
    items = balanced_items(corpus)

    model = TurnDetector()
    load_smart_turn(model, root / "models/smart-turn-v3.2-gpu.onnx")
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.05)
    steps = epochs * (len(items) // batch_size)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, learning_rate, total_steps=steps, pct_start=0.1
    )
    best = validate(model, held_out)
    print(f"{len(items)} moments per epoch, starting AUC {best:.3f}", flush=True)

    for epoch in range(1, epochs + 1):
        model.train()
        began, losses = time.time(), []
        order = rng.permutation(len(items))
        for i in range(0, len(items) - batch_size + 1, batch_size):
            batch = [items[j] for j in order[i : i + batch_size]]
            mel, finished, resume = make_batch(corpus, batch, rng)
            finished_logit, resume_logit = model(mel)
            loss = F.binary_cross_entropy_with_logits(finished_logit, finished)
            loss = loss + resume_weight * F.mse_loss(resume_logit.sigmoid(), resume)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            losses.append(loss.item())
        score = validate(model, held_out)
        print(
            f"epoch {epoch}: loss {np.mean(losses):.3f}, val AUC {score:.3f}, "
            f"{time.time() - began:.0f}s",
            flush=True,
        )
        if score > best:
            best = score
            torch.save(model.state_dict(), checkpoint)
