"""Verify the new adapter bundle against cached teacher features and real indexing/search."""
import shutil
import tempfile
from pathlib import Path

import numpy as np

from sonic_bridge.audio import read_audio
from sonic_bridge.encoders import make_encoder
from sonic_bridge.index import build_index, search
from sonic_bridge.mpnet_adapter import adapt_features
from sonic_bridge.util import read_json, write_json


def main():
    root = Path("artifacts/text-adapter-v2")
    info = read_json(Path("artifacts/text-jepa/baseline-features.json"))
    row = next(r for r in info["rows"] if r["split"] == "train")
    encoder = make_encoder("aligned", root / "selected-adapter-bundle/config.json", offline=True)
    encoder.base.torch.set_num_threads(4)
    with np.load("artifacts/text-jepa/baseline-features.npz", allow_pickle=False) as saved:
        teacher = saved["captions"][saved["caption_ids"] == row["id"]]
    expected = encoder.alignment.text_transform(adapt_features(encoder.base.text_adapter_model, teacher))
    actual = encoder.encode_text(row["captions"])
    error = float(np.max(np.abs(expected - actual)))
    np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=2e-5)
    audio = encoder.encode_audio([read_audio(Path(row["audio"]), encoder.sample_rate, 0, 10)])
    assert np.isfinite(actual).all() and np.isfinite(audio).all() and actual.shape[1] == audio.shape[1]
    validation = Path("artifacts/validation")
    validation.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=validation) as tmp:
        collection = Path(tmp) / "collection"
        collection.mkdir()
        shutil.copyfile(row["audio"], collection / Path(row["audio"]).name)
        database = Path(tmp) / "index.sqlite"
        indexed = build_index(collection, database, encoder, seconds=10, hop=10,
                              cache_dir=validation / "adapter-v2-smoke-cache")
        matches = search(database, encoder, row["captions"][0], limit=1)
        assert indexed["segments"] > 0 and matches and np.isfinite(matches[0]["score"])
    result = {"encoder": encoder.identity, "text_shape": list(actual.shape), "audio_shape": list(audio.shape),
              "cached_feature_max_absolute_error": error, "offline": True, "index_and_search": True,
              "scope": "Real model/bundle parity and one-recording index/search; integration only, no retrieval quality claim"}
    write_json(validation / "adapter-v2-smoke.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
