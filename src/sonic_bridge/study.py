"""Paired retrieval comparisons with recording-level uncertainty and a fixed gallery."""
import numpy as np

from .util import normalize


def recording_success(audio, text, audio_ids, caption_ids):
    audio, text = normalize(audio), normalize(text)
    audio_ids, caption_ids = np.asarray(audio_ids), np.asarray(caption_ids)
    scores = text @ audio.T
    successes = []
    for identifier, score in zip(caption_ids, scores):
        relevant = audio_ids == identifier
        if not relevant.any():
            raise ValueError("Caption has no matching recording")
        successes.append(float(np.all(score[~relevant] < score[relevant].max())))
    return np.array([np.mean(np.asarray(successes)[caption_ids == identifier]) for identifier in audio_ids])


def paired_difference(left, right, iterations=5000, seed=2026):
    """Inputs: aligned per-recording caption success rates, optionally [seeds, recordings]."""
    left, right = np.asarray(left), np.asarray(right)
    if left.shape != right.shape or left.ndim not in {1, 2}:
        raise ValueError("Paired arrays must have matching [recordings] or [seeds, recordings] shapes")
    delta = left - right
    per_recording = delta if delta.ndim == 1 else delta.mean(0)
    generator = np.random.default_rng(seed)
    values = np.concatenate([per_recording[generator.integers(0, len(per_recording),
                             (min(100, iterations - offset), len(per_recording)))].mean(1)
                             for offset in range(0, iterations, 100)])
    return {"delta_recall1": float(delta.mean()), "ci95": np.quantile(values, [.025, .975]).tolist(),
            "per_seed_delta": delta.mean(1).tolist() if delta.ndim == 2 else None,
            "uncertainty": "Paired recording bootstrap; all captions stay together; fixed candidate gallery. "
                           "Seed-average interval is conditional on the observed seeds, not seed uncertainty."}
