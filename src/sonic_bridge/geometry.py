"""Geometry diagnostics and leakage-safe alignment selection for frozen representations."""
from __future__ import annotations

import numpy as np

from .alignment import Alignment
from .experiments import retrieval
from .util import normalize


def spectrum(features):
    x = np.asarray(features, dtype=np.float64)
    centered = x - x.mean(0)
    singular = np.linalg.svd(centered, full_matrices=False, compute_uv=False)
    energy = singular ** 2
    probabilities = energy / max(float(energy.sum()), 1e-30)
    positive = probabilities[probabilities > 0]
    effective_rank = float(np.exp(-np.sum(positive * np.log(positive)))) if energy.sum() else 0.
    return {"rows": len(x), "dimensions": x.shape[1], "effective_rank": effective_rank,
            "participation_ratio": float(1 / np.sum(probabilities ** 2)) if energy.sum() else 0.,
            "norm_mean": float(np.linalg.norm(x, axis=1).mean()),
            "mean_coordinate_std": float(x.std(0).mean()),
            "numerical_rank": int(np.count_nonzero(singular > singular.max(initial=0) * max(centered.shape) * np.finfo(centered.dtype).eps)),
            "variance_90_dimensions": int(np.searchsorted(np.cumsum(probabilities), .9) + 1)
            if energy.sum() else 0, "singular_values": singular.tolist()}


def neighborhood_agreement(left, right, k=10):
    if len(left) != len(right) or not 1 <= k < len(left):
        raise ValueError("Neighborhood comparison needs paired rows and 1 <= k < rows")
    neighbors = []
    for features in [left, right]:
        x = normalize(features)
        scores = x @ x.T
        np.fill_diagonal(scores, -np.inf)
        neighbors.append(np.argsort(-scores, axis=1, kind="stable")[:, :k])
    return float(np.mean([len(set(a) & set(b)) / k for a, b in zip(*neighbors)]))


def linear_cka(left, right):
    # Biased centered linear CKA: a diagnostic, never used for model selection.
    x, y = np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)
    x, y = x - x.mean(0), y - y.mean(0)
    denominator = np.linalg.norm(x.T @ x) * np.linalg.norm(y.T @ y)
    return float(np.linalg.norm(x.T @ y) ** 2 / max(denominator, 1e-30))


def diagnostics(audio, text_targets, seed=2026):
    order = np.random.default_rng(seed).permutation(len(audio))
    k = min(10, len(audio) - 1)
    return {"audio": spectrum(audio), "text": spectrum(text_targets), "neighbors": k,
            "mutual_knn": neighborhood_agreement(audio, text_targets, k),
            "shuffled_knn": neighborhood_agreement(audio, text_targets[order], k),
            "knn_chance": k / (len(audio) - 1),
            "linear_cka_biased": linear_cka(audio, text_targets),
            "shuffled_cka_biased": linear_cka(audio, text_targets[order]),
            "note": "k-NN is per-row neighbor overlap, excluding self; CKA is biased in finite samples. "
                    "Raw norm diagnostics require pre-normalization features; cached baseline vectors are unit length."}


def choose_alignment(train_audio, train_targets, val_audio, val_captions, val_ids, val_caption_ids,
                     dimensions=(16, 64, 128, 256), alphas=(.01, .1, 1., 10.)):
    """Selection API deliberately takes no test features or labels."""
    candidates = []
    for method, values in [("ridge", alphas), ("rectangular_procrustes", [0]),
                           ("pca_procrustes", dimensions)]:
        for value in values:
            if method == "pca_procrustes" and value > min(len(train_audio) - 1, train_audio.shape[1], train_targets.shape[1]):
                continue
            bridge = Alignment.fit(train_audio, train_targets, method,
                                   alpha=value if method == "ridge" else 0,
                                   components=value if method == "pca_procrustes" else 64)
            validation = retrieval(bridge.transform(val_audio), bridge.text_transform(val_captions),
                                   val_ids, val_caption_ids)
            candidates.append({"method": method, "parameter": value, "validation": validation, "bridge": bridge})
    chosen = max(candidates, key=lambda c: c["validation"]["text_to_audio"]["recall@1"])
    records = [{k: v for k, v in c.items() if k != "bridge"} for c in candidates]
    return {"candidates": records, "selected": {k: v for k, v in chosen.items() if k != "bridge"}}, chosen["bridge"]


def select_alignment(audio, targets, captions, ids, caption_ids, splits, dimensions=(16, 64, 128, 256),
                     alphas=(.01, .1, 1., 10.), seed=7):
    """Fit train only, select validation only, then evaluate the selected map and controls once."""
    ids, caption_ids, splits = np.asarray(ids), np.asarray(caption_ids), np.asarray(splits)
    train, val = splits == "train", splits == "val"
    if not all(np.any(splits == split) for split in ["train", "val", "test"]):
        raise ValueError("Need nonempty train, val, and test feature rows")

    def score(split, bridge, bootstrap=0):
        mask = splits == split
        text_mask = np.isin(caption_ids, ids[mask])
        return retrieval(bridge.transform(audio[mask]), bridge.text_transform(captions[text_mask]),
                         ids[mask], caption_ids[text_mask], bootstrap=bootstrap)

    selection, chosen = choose_alignment(audio[train], targets[train], audio[val],
                                          captions[np.isin(caption_ids, ids[val])], ids[val],
                                          caption_ids[np.isin(caption_ids, ids[val])], dimensions, alphas)
    rng = np.random.default_rng(seed)
    shuffled = Alignment.fit(audio[train], targets[train][rng.permutation(train.sum())], "ridge", 1.)
    u, _, vt = np.linalg.svd(rng.normal(size=(audio.shape[1], targets.shape[1])), full_matrices=False)
    random = Alignment("random", (u @ vt).astype(np.float32), normalize(audio[train]).mean(0),
                       normalize(targets[train]).mean(0))
    report = {**selection, "test": score("test", chosen, bootstrap=1000),
              "controls": {"shuffled_pairs_ridge": score("test", shuffled),
                           "random_semi_orthogonal": score("test", random)},
              "selection": "Highest validation text-to-audio R@1; train-only PCA, means and fitted weights. "
                           "Random and shuffled controls are predeclared, not selected on test."}
    return report, chosen
