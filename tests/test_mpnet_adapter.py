import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from sonic_bridge.mpnet_adapter import (
    AdapterConfig,
    MPNetAdapter,
    adapt_features,
    sample_caption_views,
    train_adapter,
)
from sonic_bridge.util import file_digest, normalize, read_json, write_json


def test_identity_initialization_and_distinct_caption_view_control():
    torch.set_num_threads(2)
    cfg = AdapterConfig(dimensions=8, bottleneck=4, projection=4)
    model = MPNetAdapter(cfg).eval()
    features = normalize(np.random.default_rng(4).normal(size=(12, 8)))
    np.testing.assert_allclose(adapt_features(model, features), features, rtol=1e-6, atol=1e-6)
    x = torch.as_tensor(features)
    for good in [True, False]:
        _, (a, b) = sample_caption_views(x, np.arange(0, 13, 3), 4, torch.Generator().manual_seed(1), good)
        assert all((i != j) if good else i == j for i, j in zip(a, b))
        assert all(i // 3 == j // 3 for i, j in zip(a, b))


def test_cached_adapter_resume_and_identity_fallback_exclude_test(tmp_path):
    rng = np.random.default_rng(8)
    ids = np.array([str(i) for i in range(8)])
    splits = np.array(["train"] * 4 + ["val"] * 3 + ["test"])
    # Exact repeated captions make the identity validation baseline already perfect.
    audio = normalize(rng.normal(size=(8, 8)))
    text = np.repeat(audio, 3, axis=0)
    arrays = {"audio": audio, "captions": text, "caption_ids": np.repeat(ids, 3), "ids": ids, "splits": splits}
    corpus = {"features": text[:12], "offsets": np.arange(0, 13, 3), "ids": ids[:4], "source_sha": "fixture"}
    cfg = AdapterConfig(dimensions=8, bottleneck=4, projection=4, batch_size=4, steps=4, slices=4,
                        validation_every=2, threads=2)
    info = {"manifest_sha": "fixture", "encoder": {"backend": "fixture"}}
    full = train_adapter(corpus, arrays, info, tmp_path / "full", cfg, progress=lambda _: None)
    train_adapter(corpus, arrays, info, tmp_path / "resumed", cfg, max_steps=2, progress=lambda _: None)
    resumed = train_adapter(corpus, arrays, info, tmp_path / "resumed", cfg, resume=True, progress=lambda _: None)
    assert full["best_validation_recall1"] == resumed["best_validation_recall1"]
    assert read_json(tmp_path / "full/best.json")["step"] == 0
    left = torch.load(tmp_path / "full/resume.pt", weights_only=True)
    right = torch.load(tmp_path / "resumed/resume.pt", weights_only=True)
    for k in left["model"]:
        torch.testing.assert_close(left["model"][k], right["model"][k], atol=0, rtol=0)
    startup = tmp_path / "startup"
    write_json(startup / "adapter_config.json", read_json(tmp_path / "full/adapter_config.json"))
    train_adapter(corpus, arrays, info, startup, cfg, max_steps=1, progress=lambda _: None)
    assert file_digest(startup / "initial.safetensors") == file_digest(tmp_path / "full/initial.safetensors")
    assert (startup / "resume.pt").is_file()
    with pytest.raises(ValueError, match="resume"):
        train_adapter(corpus, arrays, info, startup, cfg)
    with pytest.raises(ValueError, match="validation/test"):
        train_adapter({**corpus, "ids": ids[4:]}, arrays, info, tmp_path / "leak", cfg)
