"""CPU-only cached-feature LeJEPA adaptation with an identity residual and semantic preservation."""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

from .geometry import spectrum
from .text_jepa import atomic_torch_save, jepa_loss, save_model
from .util import file_digest, normalize, peak_memory_bytes, read_json, write_json
from .validation import ValidationProbe


@dataclass
class AdapterConfig:
    dimensions: int = 768
    bottleneck: int = 128
    projection: int = 64
    dropout: float = .1
    batch_size: int = 128
    steps: int = 900
    learning_rate: float = .001
    preservation_weight: float = 1.
    global_views: int = 2
    sigreg_weight: float = .02
    slices: int = 128
    validation_every: int = 100
    threads: int = 4
    seed: int = 7


class MPNetAdapter(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.residual = nn.Sequential(nn.Linear(config.dimensions, config.bottleneck), nn.GELU(),
                                      nn.Dropout(config.dropout), nn.Linear(config.bottleneck, config.dimensions))
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)
        self.projector = nn.Sequential(nn.Linear(config.dimensions, config.bottleneck),
                                       nn.BatchNorm1d(config.bottleneck), nn.ReLU(),
                                       nn.Linear(config.bottleneck, config.projection))

    def forward(self, features):
        features = F.normalize(features, dim=-1)
        return F.normalize(features + self.residual(features), dim=-1)


@torch.inference_mode()
def adapt_features(model, features, batch_size=512):
    model.eval()
    device = next(model.parameters()).device
    values = [model(torch.as_tensor(features[i:i + batch_size], dtype=torch.float32, device=device)).cpu().numpy()
              for i in range(0, len(features), batch_size)]
    return np.concatenate(values)


def sample_caption_views(features, offsets, batch_size, generator, good=True):
    count = len(offsets) - 1
    indices = torch.randperm(count, generator=generator)[:min(batch_size, count)].tolist()
    if len(indices) < 2:
        raise ValueError("Need at least two training caption groups")
    first, second = [], []
    for index in indices:
        start, end = int(offsets[index]), int(offsets[index + 1])
        if end - start < 2:
            raise ValueError("Good-view training needs two captions per group")
        choices = torch.randperm(end - start, generator=generator)[:2].tolist()
        first.append(start + choices[0])
        second.append(start + (choices[1] if good else choices[0]))
    return torch.stack([features[first], features[second]]), (first, second)


def adapter_loss(model, views, config, seed):
    v, b, d = views.shape
    adapted = model(views.reshape(v * b, d))
    projected = model.projector(adapted).reshape(v, b, -1)
    loss, invariance, regularizer = jepa_loss(projected, config, seed)
    preservation = (adapted - F.normalize(views.reshape(v * b, d), dim=-1)).square().sum(-1).mean()
    return loss + config.preservation_weight * preservation, invariance, regularizer, preservation


def train_adapter(corpus, arrays, info, output, config, good=True, resume=False, progress=print, max_steps=None):
    """Fit cached *training* captions; only train/validation features reach the selector."""
    output = Path(output)
    nonempty = output.exists() and any(output.iterdir())
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(config.threads)
    torch.manual_seed(config.seed)
    train_ids = arrays["ids"][arrays["splits"] == "train"]
    val_ids = arrays["ids"][arrays["splits"] == "val"]
    test_ids = arrays["ids"][arrays["splits"] == "test"]
    if set(corpus["ids"].tolist()) & set(np.concatenate([val_ids, test_ids]).tolist()):
        raise ValueError("Adapter training corpus includes validation/test recordings")
    features = np.asarray(corpus["features"], dtype=np.float32)
    if (features.ndim != 2 or features.shape[1] != config.dimensions or not np.isfinite(features).all()
            or int(corpus["offsets"][-1]) != len(features) or np.any(np.diff(corpus["offsets"]) < 2)):
        raise ValueError("Invalid caption feature corpus")
    train_text = arrays["captions"][np.isin(arrays["caption_ids"], train_ids)]
    val_text = arrays["captions"][np.isin(arrays["caption_ids"], val_ids)]
    lengths = [int(np.sum(arrays["caption_ids"] == i)) for i in train_ids]
    probe = ValidationProbe(arrays["audio"][arrays["splits"] == "train"], arrays["audio"][arrays["splits"] == "val"],
                            lengths, val_ids, arrays["caption_ids"][np.isin(arrays["caption_ids"], val_ids)])
    signature = {"config": asdict(config), "good_views": good, "calibration_manifest_sha256": info["manifest_sha"],
                 "corpus_sha256": corpus["source_sha"], "base_encoder": info["encoder"]}
    # An interruption before the first saved optimizer state can restart from the
    # deterministic identity initialization, but never overwrite a different run.
    if nonempty and not resume:
        old = read_json(output / "adapter_config.json") if (output / "adapter_config.json").is_file() else None
        if old != signature or (output / "resume.pt").exists():
            raise ValueError("Use a new adapter output directory or resume")
    if resume and read_json(output / "adapter_config.json") != signature:
        raise ValueError("Adapter resume configuration or training corpus differs")
    write_json(output / "adapter_config.json", signature)
    model = MPNetAdapter(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=.05)
    generator = torch.Generator().manual_seed(config.seed)
    tensor = torch.as_tensor(normalize(features))
    history, best, first_step = [], -1., 0
    if resume:
        state = torch.load(output / "resume.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        generator.set_state(state["view_rng"])
        torch.set_rng_state(state["torch_rng"])
        history, best, first_step = state["history"], state["best"], state["steps"]
    else:
        save_model(output / "initial.safetensors", model)

    def validate(step):
        adapted_val = adapt_features(model, val_text)
        measured, _ = probe.score(adapt_features(model, train_text), adapted_val)
        with torch.inference_mode():
            projected_val = model.projector(torch.as_tensor(adapted_val)).numpy()
        measured["projector_geometry"] = spectrum(projected_val)
        value = measured["validation"]["text_to_audio"]["recall@1"]
        nonlocal best
        if value > best:
            best = value
            save_model(output / "best.safetensors", model)
            write_json(output / "best.json", {"step": step, **measured,
                       "selection": "Validation T2A R@1, fixed train-fitted ridge alpha=1; step-zero identity eligible"})
        return measured

    if not resume:
        history.append({"step": 0, **validate(0)})
    started = time.perf_counter()
    sums, since = np.zeros(4), 0
    final_step = first_step
    for step in range(first_step, config.steps):
        model.train()
        views, _ = sample_caption_views(tensor, corpus["offsets"], config.batch_size, generator, good)
        warmup = min(1., (step + 1) / max(config.steps * .05, 1))
        rate = config.learning_rate * warmup * (.001 + .999 * (1 + math.cos(math.pi * step / config.steps)) / 2)
        for group in optimizer.param_groups:
            group["lr"] = rate
        loss, invariance, regularizer, preservation = adapter_loss(model, views, config, config.seed + step)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite adapter loss")
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        sums += [loss.item(), invariance.item(), regularizer.item(), preservation.item()]
        since += 1
        final_step = step + 1
        terminal = final_step == config.steps or (max_steps and final_step >= max_steps)
        if final_step == 1 or final_step % config.validation_every == 0 or terminal:
            record = {"step": final_step, "loss": float(sums[0] / since), "invariance": float(sums[1] / since),
                      "sigreg": float(sums[2] / since), "preservation": float(sums[3] / since), "lr": rate,
                      **validate(final_step)}
            history.append(record)
            write_json(output / "history.json", history)
            atomic_torch_save(output / "resume.pt", {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                              "steps": final_step, "history": history, "best": best, "view_rng": generator.get_state(),
                              "torch_rng": torch.get_rng_state()})
            progress(f"Adapter seed={config.seed} good={good} preserve={config.preservation_weight} step={final_step}/{config.steps} "
                     f"loss={record['loss']:.4f} val={record['validation']['text_to_audio']['recall@1']:.4f}")
            sums, since = np.zeros(4), 0
        if terminal:
            break
    summary = {**signature, "steps_completed": final_step, "seconds_this_invocation": time.perf_counter() - started,
               "parameter_count": sum(p.numel() for p in model.parameters()), "peak_memory_bytes": peak_memory_bytes(),
               "training_recordings": len(corpus["ids"]), "training_captions": len(features), "calibration_recordings": len(train_ids),
               "best_validation_recall1": best, "best_step": read_json(output / "best.json")["step"],
               "weights_sha256": file_digest(output / "best.safetensors"), "encoder_pretrained": True,
               "base_encoder_updated": False, "test_seen_in_training_or_selection": False}
    write_json(output / "training.json", summary)
    return summary


def load_adapter(folder, checkpoint="best.safetensors"):
    folder = Path(folder)
    config = AdapterConfig(**read_json(folder / "adapter_config.json")["config"])
    model = MPNetAdapter(config)
    model.load_state_dict(load_file(str(folder / checkpoint)))
    return model.eval()
