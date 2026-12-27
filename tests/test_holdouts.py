import pytest

from sonic_bridge.holdouts import unseen_gallery, verify_frozen_audio


def test_reserved_holdout_excludes_both_known_sources_and_duplicate_contents():
    rows = [{"id": str(i), "group": f"source:{i}", "sha": f"hash:{i}", "split": "test"} for i in range(12)]
    rows[2]["sha"] = rows[0]["sha"]
    rows[3]["group"] = rows[1]["group"]
    chosen = unseen_gallery(rows, rows[:2], {"source:4"}, 5)
    assert not {r["id"] for r in chosen} & {"0", "1", "2", "3", "4"}
    assert chosen == unseen_gallery(list(reversed(rows)), rows[:2], {"source:4"}, 5)
    assert len({r["sha"] for r in chosen}) == len({r["group"] for r in chosen}) == 5
    with pytest.raises(ValueError, match="unused"):
        unseen_gallery(rows, rows, count=1)


def test_reserved_audio_must_still_match_the_frozen_content_hash():
    row = {"id": "held-out", "split": "test", "sha": "original"}
    verify_frozen_audio([row], [row], require_test_hashes=True)
    with pytest.raises(ValueError, match="content changed"):
        verify_frozen_audio([{**row, "sha": "modified"}], [row], require_test_hashes=True)
    with pytest.raises(ValueError, match="require frozen"):
        verify_frozen_audio([row], [{"id": row["id"]}], require_test_hashes=True)
