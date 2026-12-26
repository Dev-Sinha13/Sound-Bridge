import numpy as np

from sonic_bridge.alignment import Alignment
from sonic_bridge.validation import ValidationProbe, caption_recall1, caption_targets


def test_repeated_checkpoint_probe_matches_ordinary_train_only_ridge():
    rng = np.random.default_rng(7)
    audio = rng.normal(size=(12, 5))
    train = rng.normal(size=(36, 4))
    val = rng.normal(size=(8, 4))
    ids = np.repeat(["a", "b", "c", "d"], 2)
    probe = ValidationProbe(audio, audio[:4], [3] * 12, ids[::2], ids)
    measured, fast = probe.score(train, val)
    ordinary = Alignment.fit(audio, caption_targets(train, [3] * 12), "ridge", 1.)
    np.testing.assert_allclose(fast.weight, ordinary.weight, rtol=2e-6, atol=2e-6)
    np.testing.assert_allclose(fast.transform(audio), ordinary.transform(audio), atol=2e-6)
    assert measured["validation"]["text_to_audio"]["queries"] == 8


def test_caption_probe_excludes_self_and_treats_irrelevant_ties_conservatively():
    assert caption_recall1(np.eye(4), ["a", "a", "b", "b"]) == 0
    assert caption_recall1(np.repeat(np.eye(2), 2, axis=0), ["a", "a", "b", "b"]) == 1
