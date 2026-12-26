from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from sonic_bridge.text_jepa import TextJepaConfig, jepa_loss, make_views, sigreg


def test_sigreg_distinguishes_gaussian_from_collapse_and_has_gradients():
    torch.set_num_threads(2)
    torch.manual_seed(0)
    normal = torch.randn(2, 256, 16, requires_grad=True)
    collapsed = torch.zeros_like(normal)
    good, bad = sigreg(normal, 64), sigreg(collapsed, 64)
    assert good.item() < bad.item() / 10
    good.backward()
    assert torch.isfinite(normal.grad).all()
    assert normal.grad.abs().sum() > 0


def test_good_views_use_distinct_captions_bad_views_same_caption():
    tokenizer = SimpleNamespace(cls_token_id=1, sep_token_id=2, mask_token_id=3, pad_token_id=0)
    groups = [[[4, 5, 6], [7, 8, 9], [10, 11, 12]] for _ in range(4)]
    config = TextJepaConfig(mask_ratio=0)
    good, good_choices = make_views(groups, tokenizer, config, torch.Generator().manual_seed(3), True)
    bad, bad_choices = make_views(groups, tokenizer, config, torch.Generator().manual_seed(3), False)
    assert all(row[0] != row[1] for row in good_choices)
    assert all(len(set(row)) == 1 for row in bad_choices)
    assert good.shape[:2] == bad.shape[:2] == (4, 4)
    assert np.all(good[:, :, 0].numpy() == tokenizer.cls_token_id)


def test_jepa_loss_does_not_flatten_views_into_regularizer_samples():
    config = TextJepaConfig(slices=16)
    projected = torch.randn(4, 12, 8, requires_grad=True)
    loss, invariant, regularizer = jepa_loss(projected, config)
    expected = sigreg(projected, config.slices)
    assert torch.allclose(regularizer, expected)
    assert torch.allclose(loss, .98 * invariant + .02 * expected)
    loss.backward()
    assert torch.isfinite(projected.grad).all()


def test_training_resume_matches_uninterrupted_and_excludes_test(tmp_path, monkeypatch):
    from sonic_bridge.text_jepa import train_text_jepa

    class Tokenizer:
        pad_token_id, cls_token_id, sep_token_id, mask_token_id = 0, 1, 2, 3

        def __len__(self):
            return 32

        def __call__(self, text, **kwargs):
            assert "FORBIDDEN_TEST_CAPTION" not in text
            return {"input_ids": [4 + ord(c) % 28 for c in text[:5]]}

    monkeypatch.setattr("sonic_bridge.text_jepa.AutoTokenizer.from_pretrained", lambda *a, **k: Tokenizer())
    rng = np.random.default_rng(2)
    splits = np.array(["train"] * 4 + ["val"] * 2 + ["test"] * 2)
    rows = [{"id": str(i), "split": split,
             "captions": ["FORBIDDEN_TEST_CAPTION"] if split == "test" else [f"clip{i}", f"sound{i}"]}
            for i, split in enumerate(splits)]
    arrays = {"audio": rng.normal(size=(8, 6)).astype(np.float32), "ids": np.array([str(i) for i in range(8)]),
              "splits": splits}
    config = TextJepaConfig(width=16, layers=1, projector_width=16, projection=8, slices=8,
                            batch_size=2, epochs=2, threads=2, validation_every=1,
                            checkpoint_representations=["-1_cls", "-1_mean"], keep_epoch_checkpoints=True)
    info = {"rows": rows, "manifest_sha": "fixture"}
    full = train_text_jepa(arrays, info, tmp_path / "full", config, progress=lambda s: None)
    train_text_jepa(arrays, info, tmp_path / "resume", config, max_steps=2, progress=lambda s: None)
    resumed = train_text_jepa(arrays, info, tmp_path / "resume", config, resume=True, progress=lambda s: None)
    assert full["steps"] == resumed["steps"] == 4
    assert full["best_validation_recall1"] == resumed["best_validation_recall1"]
    from sonic_bridge.util import read_json
    choices = read_json(tmp_path / "full/best-representations.json")
    assert set(choices) == {"-1_cls", "-1_mean"}
    assert (tmp_path / "full/epoch-002.safetensors").exists()
    assert choices == read_json(tmp_path / "resume/best-representations.json")
    left = torch.load(tmp_path / "full/resume.pt", weights_only=True)
    right = torch.load(tmp_path / "resume/resume.pt", weights_only=True)
    for key in left["model"]:
        torch.testing.assert_close(left["model"][key], right["model"][key], rtol=0, atol=0)


def test_single_pass_representations_match_individual_extraction():
    from sonic_bridge.text_jepa import TextJepa, embed_captions, embed_representations
    tokenizer = SimpleNamespace(cls_token_id=1, sep_token_id=2, pad_token_id=0)
    config = TextJepaConfig(width=16, layers=1, heads=4, projector_width=16, projection=8)
    model = TextJepa(config, 32, 0).eval()
    groups = [[[4, 5, 6], [7, 8]], [[10, 11], [12, 13, 14]]]
    names = ["-1_cls", "-1_mean", "0_mean", "projector"]
    features = embed_representations(model, groups, tokenizer, names)
    for name in names:
        layer, pooling = (-1, "projector") if name == "projector" else name.split("_")
        direct = embed_captions(model, groups, tokenizer, int(layer), pooling)
        np.testing.assert_allclose(features[name], direct, atol=1e-6, rtol=1e-5)
