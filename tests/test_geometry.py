import numpy as np

from sonic_bridge.alignment import Alignment
from sonic_bridge.geometry import diagnostics, linear_cka, neighborhood_agreement, spectrum
from sonic_bridge.util import normalize


def test_geometry_rotation_and_shuffled_control():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(80, 6))
    q, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    y = x @ q
    assert neighborhood_agreement(x, y) == 1
    assert np.isclose(linear_cka(x, y), 1)
    report = diagnostics(x, y)
    assert report["mutual_knn"] > report["shuffled_knn"] + .5
    assert report["audio"]["effective_rank"] <= 6.01


def test_collapsed_representation_has_zero_effective_dimension():
    report = spectrum(np.ones((20, 8)))
    assert report["effective_rank"] == report["participation_ratio"] == 0
    assert report["numerical_rank"] == report["variance_90_dimensions"] == 0
    assert report["mean_coordinate_std"] == 0


def test_pca_rotation_recovers_shared_low_rank_space_and_roundtrips(tmp_path):
    rng = np.random.default_rng(9)
    z = normalize(rng.normal(size=(150, 4)))
    qa, _ = np.linalg.qr(rng.normal(size=(9, 4)))
    qb, _ = np.linalg.qr(rng.normal(size=(7, 4)))
    a, b = z @ qa.T, z @ qb.T
    bridge = Alignment.fit(a[:100], b[:100], "pca_procrustes", components=4)
    bridge.save(tmp_path / "map.npz")
    loaded = Alignment.load(tmp_path / "map.npz")
    scores = loaded.transform(a[100:]) @ loaded.text_transform(b[100:]).T
    assert np.mean(scores.argmax(1) == np.arange(50)) == 1
    assert loaded.transform(a).shape == (150, 4)
