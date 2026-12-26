import json

import numpy as np
import pytest

from sonic_bridge.alignment import Alignment
from sonic_bridge.bundles import export_alignment, publish_experiment
from sonic_bridge.encoders import adapter_identity, trained_text_identity
from sonic_bridge.util import file_digest, read_json, write_json


def test_exports_only_validation_selected_artifact_and_pins_integrity(tmp_path):
    experiment = tmp_path / "experiment"
    experiment.mkdir()
    encoder = {"backend": "jepa", "audio_model": "audio-model", "audio_revision": "a" * 40,
               "text_model": "text-model", "text_revision": "b" * 40}
    bridge = Alignment.fit(np.eye(3), np.eye(3), "ridge")
    bridge.save(experiment / "chosen.npz")
    write_json(experiment / "chosen.json", {"encoder": encoder})
    write_json(experiment / "report.json", {"encoder": encoder, "selected_artifact": "chosen.npz", "synthetic": True})
    result = export_alignment(experiment, tmp_path / "bundle")
    config = read_json(tmp_path / "bundle" / "config.json")
    assert result["synthetic"]
    assert config["alignment"] == "alignment.npz"
    assert config["alignment_sha256"] == file_digest(experiment / "chosen.npz")
    assert config["audio_revision"] == "a" * 40
    assert config["synthetic_calibration"]
    published = publish_experiment(experiment, tmp_path / "workspace", "example")
    assert (tmp_path / "workspace" / "experiments" / "example" / "chosen.npz").exists()
    assert publish_experiment(experiment, tmp_path / "workspace", "example") == published
    with pytest.raises(ValueError, match="Experiment name"):
        publish_experiment(experiment, tmp_path / "workspace", "../escape")
    assert export_alignment(experiment, tmp_path / "bundle") == result
    (tmp_path / "bundle" / "alignment.npz").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="new or empty"):
        export_alignment(experiment, tmp_path / "bundle")
    report = json.loads((experiment / "report.json").read_text())
    report["selected_artifact"] = "../../escape.npz"
    write_json(experiment / "report.json", report)
    with pytest.raises(ValueError, match="Invalid selected"):
        export_alignment(experiment, tmp_path / "second")


def test_text_jepa_bundle_copies_weights_and_detects_tampering(tmp_path):
    run, experiment = tmp_path / "run", tmp_path / "experiment"
    run.mkdir()
    experiment.mkdir()
    write_json(run / "config.json", {"config": {"width": 16}})
    (run / "best.safetensors").write_bytes(b"fixture weights: never loaded")
    base = {"backend": "jepa", "audio_model": "audio", "audio_revision": "a" * 40}
    encoder = trained_text_identity(base, run, 1, "mean")
    Alignment.fit(np.eye(3), np.eye(3)).save(experiment / "selected.npz")
    write_json(experiment / "selected.json", {"encoder": encoder})
    write_json(experiment / "report.json", {"encoder": encoder, "selected_artifact": "selected.npz",
               "text_jepa_source": str(run)})
    destination = tmp_path / "portable"
    exported = export_alignment(experiment, destination)
    config = read_json(destination / "config.json")
    assert config["text_jepa"] == "text-jepa"
    assert config["text_pooling"] == "mean" and config["text_layer"] == 1
    assert file_digest(destination / "text-jepa/best.safetensors") == encoder["text_revision"]
    assert export_alignment(experiment, destination) == exported
    (destination / "text-jepa/config.json").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="new or empty"):
        export_alignment(experiment, destination)
    (run / "best.safetensors").write_bytes(b"tampered source")
    with pytest.raises(ValueError, match="integrity"):
        export_alignment(experiment, tmp_path / "other")


def test_mpnet_adapter_bundle_keeps_pretrained_identity_and_pins_extra_weights(tmp_path):
    run, experiment = tmp_path / "run", tmp_path / "experiment"
    run.mkdir()
    experiment.mkdir()
    base = {"backend": "jepa", "audio_model": "audio", "audio_revision": "a" * 40,
            "text_model": "mpnet", "text_revision": "b" * 40}
    write_json(run / "adapter_config.json", {"base_encoder": base})
    (run / "best.safetensors").write_bytes(b"fixture adapter; not loaded")
    encoder = adapter_identity(base, run)
    Alignment.fit(np.eye(3), np.eye(3)).save(experiment / "selected.npz")
    write_json(experiment / "selected.json", {"encoder": encoder})
    write_json(experiment / "report.json", {"encoder": encoder, "selected_artifact": "selected.npz",
               "text_adapter_source": str(run)})
    destination = tmp_path / "portable"
    result = export_alignment(experiment, destination)
    config = read_json(destination / "config.json")
    assert config["text_revision"] == base["text_revision"]
    assert config["text_adapter"] == "text-adapter"
    assert file_digest(destination / "text-adapter/best.safetensors") == encoder["text_adapter_sha256"]
    assert export_alignment(experiment, destination) == result
    (destination / "text-adapter/best.safetensors").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="new or empty"):
        export_alignment(experiment, destination)
