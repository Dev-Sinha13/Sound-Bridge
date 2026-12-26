"""Train/validation-only probes shared by text encoders and cached-feature adapters."""
import numpy as np

from .alignment import Alignment
from .experiments import retrieval
from .geometry import spectrum
from .util import normalize


def caption_targets(features, lengths):
    ends = np.cumsum([0, *lengths])
    if ends[-1] != len(features):
        raise ValueError("Caption lengths do not match the feature rows")
    return np.stack([normalize(normalize(features[ends[i]:ends[i + 1]]).mean(0)) for i in range(len(lengths))])


def caption_recall1(features, caption_ids):
    x = normalize(features)
    ids = np.asarray(caption_ids)
    scores = x @ x.T
    np.fill_diagonal(scores, -np.inf)
    relevant = ids[:, None] == ids[None, :]
    np.fill_diagonal(relevant, False)
    if not relevant.any(1).all():
        raise ValueError("Every query needs another caption of its recording")
    best = np.where(relevant, scores, -np.inf).max(1)
    return float(np.mean(np.all((scores < best[:, None]) | relevant, axis=1)))


class ValidationProbe:
    """No test inputs. Factor the fixed ridge system once for repeated checkpoint probes."""

    def __init__(self, train_audio, val_audio, train_lengths, val_ids, val_caption_ids, alpha=1.):
        x = normalize(train_audio).astype(np.float64)
        self.audio_mean = x.mean(0)
        x = x - self.audio_mean
        self.operator = np.linalg.solve(x.T @ x + alpha * np.eye(x.shape[1]), x.T)
        self.val_audio, self.lengths = val_audio, train_lengths
        self.val_ids, self.val_caption_ids, self.alpha = val_ids, val_caption_ids, alpha

    def score(self, train_text, val_text):
        targets = normalize(caption_targets(train_text, self.lengths)).astype(np.float64)
        mean = targets.mean(0)
        bridge = Alignment("ridge", (self.operator @ (targets - mean)).astype(np.float32),
                           self.audio_mean.astype(np.float32), mean.astype(np.float32), self.alpha)
        metrics = retrieval(bridge.transform(self.val_audio), bridge.text_transform(val_text),
                            self.val_ids, self.val_caption_ids)
        return {"validation": metrics, "caption_recall1": caption_recall1(val_text, self.val_caption_ids),
                "raw_geometry": spectrum(val_text)}, bridge
