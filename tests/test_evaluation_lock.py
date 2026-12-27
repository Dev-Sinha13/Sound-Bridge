import pytest

from sonic_bridge.evaluation_lock import seal_choices, verify_choices


def test_test_gallery_cannot_be_scored_without_a_lock_or_after_model_changes(tmp_path):
    manifest, protocol, weights = [tmp_path / name for name in ["manifest.jsonl", "protocol.md", "weights.safetensors"]]
    for path in [manifest, protocol, weights]:
        path.write_text(path.name, encoding="utf-8")
    lock = tmp_path / "selection-lock.json"
    with pytest.raises(ValueError, match="requires"):
        verify_choices(lock, manifest, protocol)
    models = [{"name": "adapter", "assets": [str(weights)]}]
    registered = seal_choices(lock, manifest, protocol, models, "full-good-p1")
    assert verify_choices(lock, manifest, protocol) == registered
    assert seal_choices(lock, manifest, protocol, models, "full-good-p1") == registered
    with pytest.raises(ValueError, match="sealed"):
        seal_choices(lock, manifest, protocol, models, "full-good-p01")
    manifest.write_text("changed membership", encoding="utf-8")
    with pytest.raises(ValueError, match="manifest or protocol"):
        verify_choices(lock, manifest, protocol)
    manifest.write_text(manifest.name, encoding="utf-8")
    weights.write_bytes(b"new weights")
    with pytest.raises(ValueError, match="changed"):
        verify_choices(lock, manifest, protocol)
