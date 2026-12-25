import numpy as np
import pytest

from sonic_bridge.study import paired_difference, recording_success


def test_paired_recording_success_is_conservative_on_ties_and_clusters_captions():
    audio = np.eye(2)
    text = np.array([[1, 0], [1, 0], [1, 1], [0, 1]])
    success = recording_success(audio, text, ["a", "b"], ["a", "a", "b", "b"])
    assert success.tolist() == [1., .5]
    delta = paired_difference(np.array([success, success]), np.zeros((2, 2)), iterations=100)
    assert delta["delta_recall1"] == .75
    assert delta["per_seed_delta"] == [.75, .75]
    assert delta["ci95"] == [.5, 1.]
    assert paired_difference(success, success, iterations=100)["ci95"] == [0., 0.]
    with pytest.raises(ValueError):
        paired_difference(np.zeros(3), np.zeros(2))
