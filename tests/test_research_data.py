import numpy as np

from sonic_bridge.research_data import cached_baseline
from sonic_bridge.util import file_digest, write_json


def test_native_snapshot_does_not_require_training_embeddings(tmp_path, monkeypatch):
    manifest, report = tmp_path / "manifest.jsonl", tmp_path / "report.json"
    manifest.write_text("fixture", encoding="utf-8")
    write_json(report, {"manifest_sha": file_digest(manifest), "encoder": {"backend": "clap"}})
    rows = []
    for split in ["train", "val", "test"]:
        audio = tmp_path / f"{split}.wav"
        audio.write_bytes(b"unused fixture")
        rows.append({"audio": str(audio), "id": split, "split": split})
    monkeypatch.setattr("sonic_bridge.research_data.load_manifest", lambda _: rows)

    def extract_native(test_rows, *args):
        assert [r["split"] for r in test_rows] == ["test"]
        feature = np.ones((1, 3), dtype=np.float32)
        return feature, feature, feature, np.array(["test"])

    monkeypatch.setattr("sonic_bridge.research_data.extract", extract_native)
    destination = tmp_path / "native.npz"
    arrays, info = cached_baseline(manifest, report, tmp_path / "cache", destination, test_only=True)
    assert arrays["ids"].tolist() == ["test"] and info["test_only"]
    # Reuse the verified snapshot without re-extracting or requesting train features.
    monkeypatch.setattr("sonic_bridge.research_data.extract", lambda *a: (_ for _ in ()).throw(AssertionError()))
    reused, _ = cached_baseline(manifest, report, tmp_path / "cache", destination, test_only=True)
    np.testing.assert_array_equal(reused["audio"], arrays["audio"])
