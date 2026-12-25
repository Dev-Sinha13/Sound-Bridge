"""Verify an exported trained text JEPA's offline inference on an existing recording."""
import argparse
from pathlib import Path

import numpy as np

from sonic_bridge.audio import read_audio
from sonic_bridge.encoders import make_encoder
from sonic_bridge.research_data import caption_rows
from sonic_bridge.text_jepa import embed_captions, tokenize_groups
from sonic_bridge.util import normalize, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("artifacts/text-jepa/selected-good-bundle/config.json"))
    args = parser.parse_args()
    encoder = make_encoder("aligned", args.config, offline=True)
    encoder.base.torch.set_num_threads(4)
    row = caption_rows("artifacts/text-jepa/fresh-manifest.jsonl")[0]
    texts = row["captions"]
    direct = embed_captions(encoder.base.text_model,
                           tokenize_groups([row], encoder.base.tokenizer), encoder.base.tokenizer,
                           encoder.base.text_layer, encoder.base.text_pooling)
    expected = encoder.alignment.text_transform(normalize(direct))
    actual = encoder.encode_text(texts)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
    audio = encoder.encode_audio([read_audio(Path(row["audio"]), encoder.sample_rate, 0, 10)])
    assert audio.shape == (1, actual.shape[1]) and actual.shape[0] == len(texts)
    assert np.isfinite(audio).all() and np.isfinite(actual).all()
    result = {"encoder": encoder.identity, "audio_shape": list(audio.shape), "text_shape": list(actual.shape),
              "offline": True, "text_feature_parity": True,
              "scope": "Actual exported model forward passes and feature parity; not a retrieval quality estimate"}
    write_json(Path("artifacts/validation/text-jepa-smoke.json"), result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
