"""Publish a compact, path-free account of the locked CPU adapter study."""
import os
import platform
from importlib.metadata import version
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sonic_bridge.evaluation_lock import verify_choices
from sonic_bridge.study import paired_difference
from sonic_bridge.util import read_json, write_json

ROOT = Path("artifacts/text-adapter-v2")
CASES = [("old-text", "Previous small text JEPA"), ("corrected", "Corrected checkpoint selection"),
         ("adapter-pilot-good-p1", "MPNet adapter · pilot captions · preserve 1"),
         ("adapter-full-good-p1", "MPNet adapter · full captions · preserve 1"),
         ("adapter-full-good-p01", "MPNet adapter · full captions · preserve 0.1"),
         ("adapter-full-bad-p1", "MPNet adapter · same-caption control"),
         ("mpnet", "Frozen Audio-JEPA + MPNet"), ("clap", "Native CLAP"), ("finelap", "Native FineLAP")]


def compact_summary(value):
    # Full spectra remain in local experiment files; publish aggregate diagnostics.
    if isinstance(value, dict):
        return {k: compact_summary(v) for k, v in value.items() if k != "singular_values"}
    if isinstance(value, list):
        return [compact_summary(v) for v in value]
    return value


def main():
    summary = read_json(ROOT / "comparison.json")
    lock = verify_choices(ROOT / "selection-lock.json", ROOT / "reserved-manifest.jsonl", "docs/text-adapter-v2-protocol.md")
    by_name = {r["name"]: r for r in summary["records"]}
    public = {k: summary[k] for k in ["selection_lock_sha256", "manifest_sha256", "feature_shas", "primary_adapter_arm",
                                     "comparisons", "recordings", "captions", "scope"]}
    public.update(protocol_sha256=lock["protocol_sha256"], sealed_at_utc=lock["sealed_at_utc"], records=summary["records"], selected_choices=[])
    public["environment"] = {"python": platform.python_version(), "os": platform.system(), "logical_cpus": os.cpu_count(),
                             "training_device": "cpu", **{name: version(name) for name in ["torch", "numpy", "transformers", "safetensors"]}}
    exported = []
    for family in ["adapter", "corrected"]:
        choices = [c for c in lock["models"] if c["family"] == family and
                   (family != "adapter" or c.get("arm") == summary["primary_adapter_arm"])]
        choice = max(choices, key=lambda c: c["validation"]["text_to_audio"]["recall@1"])
        exported.append({"name": choice["name"], "family": family, "seed": choice["seed"],
                         "validation": choice["validation"], "test": by_name[choice["name"]]["test"]})
    public["exported_validation_choices"] = exported
    for choice in lock["models"]:
        item = {k: choice[k] for k in ["name", "family", "encoder", "seed", "arm", "representation", "selected", "validation"] if k in choice}
        if choice["family"] in {"adapter", "corrected"}:
            training = read_json(Path(choice["run"]) / "training.json")
            best = read_json(Path(choice["run"]) / "best.json")
            item["training"] = training
            item["training_checkpoint_probe"] = best
            if choice["family"] == "corrected":
                item["checkpoint_representations"] = read_json(Path(choice["run"]) / "best-representations.json")
        public["selected_choices"].append(item)
    write_json(Path("docs/text-adapter-v2-results.json"), compact_summary(public))
    lines = ["# CPU checkpoint correction and MPNet adapter results", "",
             ("All model choices were sealed before scoring this new 200-recording / 1,000-caption Clotho gallery. "
             "Original pilot, first-fresh, example-library and all ESC-50 sources were excluded, together with prior content hashes. "
             "The gallery is new to this project's evaluations; upstream pretraining overlap remains unknown."), "",
             f"Primary adapter arm, chosen on mean validation score across three seeds: **{summary['primary_adapter_arm']}**.", "",
             "| Method | T→A R@1 | R@5 | R@10 | A→T R@1 |", "|---|---:|---:|---:|---:|"]
    means, lower, upper = [], [], []
    for prefix, label in CASES:
        names = [prefix] if prefix in {"mpnet", "clap", "finelap"} else [f"{prefix}-seed{s}" for s in [7, 23, 42]]
        records = [by_name[n] for n in names]
        cells = [100 * np.mean([r["test"][direction][metric] for r in records]) for direction, metric in
                 [("text_to_audio", "recall@1"), ("text_to_audio", "recall@5"), ("text_to_audio", "recall@10"), ("audio_to_text", "recall@1")]]
        lines.append(f"| {label} | " + " | ".join(f"{value:.2f}%" for value in cells) + " |")
        success = []
        for name in names:
            with np.load(ROOT / "evaluations" / name / "successes.npz", allow_pickle=False) as saved:
                success.append(saved["success"])
        values = np.stack(success)
        interval = paired_difference(values, np.zeros_like(values))["ci95"]
        means.append(cells[0]); lower.append(100 * interval[0]); upper.append(100 * interval[1])
    lines += ["", ("Rows with trained models average seeds 7/23/42; native/frozen references are single fixed models. "
              "All methods share this gallery. These are not comparisons between scores from different test galleries."), "",
              "## Paired comparisons", "",
              ("Differences are percentage points. Recording bootstrap keeps all five captions together and the candidate gallery fixed. "
              "Intervals are conditional on the observed seeds, descriptive, and not adjusted for multiple comparisons."), "",
              "| Difference | Mean delta | 95% recording interval |", "|---|---:|---:|"]
    for key, label in [("primary_adapter_minus_mpnet", "Primary adapter minus frozen MPNet"),
                       ("corrected_minus_old_text", "Corrected checkpoints minus previous text JEPA"),
                       ("full_good_minus_same_caption", "Full-corpus good views minus same-caption control"),
                       ("full_minus_pilot", "Full caption corpus minus pilot corpus, matched updates"),
                       ("strong_minus_weak_preservation", "Preservation 1 minus preservation 0.1")]:
        value = summary["comparisons"][key]
        lines.append(f"| {label} | {100 * value['delta_recall1']:+.2f} | [{100 * value['ci95'][0]:+.2f}, {100 * value['ci95'][1]:+.2f}] |")
    delta = summary["comparisons"]["primary_adapter_minus_mpnet"]
    if delta["ci95"][0] > 0:
        verdict = "The primary adapter improved the paired point estimate with a positive descriptive recording interval. This still needs independent replication."
    elif delta["ci95"][1] < 0:
        verdict = "The primary adapter underperformed frozen MPNet on this reserved gallery."
    else:
        verdict = "The study did not establish a clear adapter improvement over frozen MPNet: the paired interval includes zero."
    fallback = sum(read_json(Path(c["run"]) / "best.json")["step"] == 0 for c in lock["models"] if c["family"] == "adapter")
    lines += ["", verdict, "",
              (f"Identity fallback was selected for **{fallback} of 12** adapter runs under the fixed checkpoint probe. "
              "Such runs preserve MPNet and are not evidence of a learned improvement."), "",
              "## What changed and what did not", "",
              ("The corrected text runs preserve the original optimizer trajectory: their weights were checked against the original selected "
              "epoch checkpoints. Each layer/pooling now keeps its own checkpoint. Any benefit is from retaining/selecting a different "
              "trained state rather than changing that text training recipe."), "",
              ("The adapter is pretrained MPNet plus a small identity-initialized residual, trained on whole-caption views. "
              "Full-corpus arms use 3,828 training groups / 19,140 captions, compared with 1,000 / 5,000 in the pilot arm. "
              "All adapter arms use the same 900 updates and validation schedule. Audio calibration remains 1,000 paired recordings. "
              "These counts exclude MPNet/Audio-JEPA pretraining and do not establish total training-data efficiency."), "",
              ("Training and inference used the existing CPU environment with bounded concurrency. Host suspensions affected epoch wall times, "
              "so no isolated throughput claim is made. No GPU or new hosted service was used. Weights and vectors remain local."), "",
              ("The exported adapter and corrected text model are chosen on validation, independently of their reserved scores. "
              "CLAP remains the app default. Export/search integration is a functional check, not a quality benchmark."), "",
              ("Exports are individual validation-selected runs, while the main table averages three seeds: " +
               "; ".join(f"`{r['name']}` (reserved T→A R@1 {100 * r['test']['text_to_audio']['recall@1']:.2f}%)" for r in exported) + "."), "",
              "![Reserved-gallery retrieval with recording intervals](assets/text-adapter-v2-retrieval.png)", "",
              ("Error bars resample recordings and average over the fixed observed seeds. "
              "See the [registered protocol](text-adapter-v2-protocol.md), [machine-readable results](text-adapter-v2-results.json), "
              "and [previous pilot](text-jepa-results.md)."), ""]
    Path("docs/text-adapter-v2-results.md").write_text("\n".join(lines), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(10, 5.7), constrained_layout=True)
    y = np.arange(len(CASES))
    means = np.asarray(means)
    errors = np.array([means - np.asarray(lower), np.asarray(upper) - means])
    ax.barh(y, means, color=["#64748b", "#6366f1", "#0d9488", "#0d9488", "#14b8a6", "#94a3b8", "#d97706", "#2563eb", "#1d4ed8"])
    ax.errorbar(means, y, xerr=errors, fmt="none", ecolor="#111827", capsize=3, linewidth=1)
    ax.set_yticks(y, [label.replace(" · ", " / ") for _, label in CASES], fontsize=9)
    ax.invert_yaxis()
    ax.set(xlabel="Text → audio Recall@1 (%) · reserved 200-recording gallery", title="CPU study v2: validation choices frozen before scoring", xlim=(0, max(upper) * 1.12))
    ax.grid(axis="x", alpha=.15)
    ax.spines[["top", "right"]].set_visible(False)
    Path("docs/assets").mkdir(exist_ok=True)
    fig.savefig("docs/assets/text-adapter-v2-retrieval.png", dpi=160)
    plt.close(fig)
    print("Wrote docs/text-adapter-v2-results.md", flush=True)


if __name__ == "__main__":
    main()
