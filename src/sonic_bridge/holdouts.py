"""Deterministic source/content exclusions for an unexamined evaluation gallery."""
from .util import digest


def unseen_gallery(rows, seen_rows, excluded_groups=(), count=200, tag="adapter-v2"):
    if count < 1:
        raise ValueError("Holdout count must be positive")
    groups = set(excluded_groups) | {r["group"] for r in seen_rows}
    hashes = {r["sha"] for r in seen_rows}
    candidates = sorted((r for r in rows if r["split"] == "test" and r["group"] not in groups and r["sha"] not in hashes),
                        key=lambda r: (digest({"protocol": tag, "group": r["group"]}), r["id"]))
    selected, used_groups, used_hashes = [], set(), set()
    for row in candidates:
        if row["group"] not in used_groups and row["sha"] not in used_hashes:
            selected.append(row)
            used_groups.add(row["group"])
            used_hashes.add(row["sha"])
        if len(selected) == count:
            return sorted(selected, key=lambda r: r["id"])
    raise ValueError(f"Only {len(selected)} unused source/content groups remain; need {count}")
