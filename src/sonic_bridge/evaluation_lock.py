"""Seal validation choices before scoring a reserved gallery."""
from datetime import UTC, datetime
from pathlib import Path

from .util import file_digest, read_json, write_json


def seal_choices(path, manifest, protocol, models, primary_adapter_arm):
    path = Path(path)
    existing = read_json(path) if path.exists() else None
    assets = {}
    for model in models:
        for item in model.get("assets", []):
            source = Path(item).resolve()
            assets[str(source)] = file_digest(source)
    payload = {"manifest_sha256": file_digest(Path(manifest)), "protocol_sha256": file_digest(Path(protocol)),
               "models": models, "primary_adapter_arm": primary_adapter_arm, "assets_sha256": assets,
               "sealed_at_utc": existing["sealed_at_utc"] if existing else datetime.now(UTC).isoformat(),
               "selection": "Every checkpoint, representation, map and primary adapter arm fixed on validation before reserved scoring"}
    if existing and existing != payload:
        raise ValueError("Refusing to change sealed model choices")
    write_json(path, payload)
    return payload


def verify_choices(path, manifest, protocol):
    path = Path(path)
    if not path.is_file():
        raise ValueError("Reserved scoring requires a sealed selection lock")
    lock = read_json(path)
    if (lock["manifest_sha256"] != file_digest(Path(manifest))
            or lock["protocol_sha256"] != file_digest(Path(protocol))):
        raise ValueError("Reserved manifest or protocol differs from the sealed choice")
    for source, expected in lock["assets_sha256"].items():
        if file_digest(Path(source)) != expected:
            raise ValueError("A selected model, map or configuration changed after sealing")
    return lock
