"""Write small public result tables and training curves without weights, data or local paths."""
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sonic_bridge.util import read_json, write_json


def main():
    root, destination = Path("artifacts/text-jepa"), Path("docs")
    study = read_json(root / "comparison.json")
    records = study["records"]
    public = {"scope": study["scope"], "comparisons": study["comparisons"], "runs": [],
              "manifest_sha256": read_json(root / "baseline-features.json")["manifest_sha"],
              "fresh_manifest_sha256": read_json(root / "fresh-manifest.provenance.json")["manifest_sha256"]}
    public["references"] = [{k: r[k] for k in ["name", "gallery", "metrics"]}
                            for r in records if r["name"] not in {"good", "bad", "initial"}]
    selected_good = read_json(Path(study["selected_good_run"]) / "report.json")
    public["selected_good"] = {k: selected_good[k] for k in ["selected_representation", "selected", "test", "fresh_test"]}
    public["selected_good"]["seed"] = selected_good["results"][0]["seed"]
    for view in ["good", "bad", "initial"]:
        for seed in [7, 23, 42]:
            report = read_json(root / f"eval-{view}-seed{seed}/report.json")
            training = read_json(root / f"{'good' if view == 'initial' else view}-seed{seed}/training.json")
            history = read_json(root / f"{'good' if view == 'initial' else view}-seed{seed}/history.json")
            public["runs"].append({"view": view, "seed": seed, "config": training["config"],
                "checkpoint": report["checkpoint"], "optimized_steps": 0 if view == "initial" else training["steps"],
                "selected_epoch": 0 if view == "initial" else read_json(root / f"{view}-seed{seed}/best.json")["epoch"],
                "selected_representation": report["selected_representation"], "alignment": report["selected"],
                "original_test": report["test"], "fresh_test": report["fresh_test"], "controls": report["controls"],
                "fresh_controls": report.get("fresh_controls"),
                "raw_validation_geometry": report["raw_caption_geometry_validation"],
                "weights_sha256": report["weights_sha256"],
                "recorded_epoch_wall_seconds": 0 if view == "initial" else sum(r["seconds"] for r in history),
                "last_training_invocation_seconds": 0 if view == "initial" else training["seconds_this_invocation"],
                "peak_training_memory_bytes": None if view == "initial" else training["peak_memory_bytes"]})
    public["baseline_geometry"] = read_json(root / "baseline-geometry/report.json")
    write_json(destination / "text-jepa-results.json", public)
    lines = ["# Text JEPA pilot results", "", study["scope"], "",
             ("All retrieval scores below are text-to-audio Recall@1, with 200 candidate recordings and five query captions per recording. "
             "For trained/random arms, the table gives the mean and range across seeds 7, 23 and 42. "
             "Trained checkpoints, representations and maps use validation selection; random initial checkpoints are fixed in advance. "
             "The original gallery was previously examined; "
             "the additional gallery excludes all original pilot and example-library sources and was frozen before scoring."), "",
             "| Encoder / control | Original gallery | Fresh internal gallery |", "|---|---:|---:|"]
    for name, label in [("good", "Audio-JEPA + good-view text JEPA"), ("bad", "Audio-JEPA + same-caption text JEPA"),
                        ("initial", "Audio-JEPA + random text initialization"), ("MPNet", "Audio-JEPA + MPNet"),
                        ("clap", "CLAP native"), ("finelap", "FineLAP native")]:
        cells = []
        for gallery in ["original", "fresh"]:
            values = study["comparisons"][gallery]["recall1"]
            if name in {"good", "bad", "initial"}:
                scores = [values[f"{name}-{seed}"] * 100 for seed in [7, 23, 42]]
                cells.append(f"{np.mean(scores):.2f}% ({min(scores):.1f}–{max(scores):.1f}%)")
            else:
                cells.append(f"{100 * values[name]:.1f}%" if name in values else "Not evaluated")
        lines.append(f"| {label} | {cells[0]} | {cells[1]} |")
    if all(study["comparisons"][gallery]["good_minus_mpnet"]["ci95"][1] < 0 for gallery in ["original", "fresh"]):
        lines += ["", ("**The compact good-view model did not improve retrieval over MPNet.** "
                  "Good versus same-caption intervals include zero on both galleries. "
                  "The small original-gallery advantage over random initialization does not repeat on the fresh gallery. "
                  "These results do not establish a practical benefit from good-view training under this model/data/compute budget.")]
    lines += ["", "## Paired comparisons", "",
              ("Differences are percentage points, averaged across the three matched seeds. Intervals resample recordings, "
              "keeping all captions together and the gallery fixed. They are conditional on these seeds and are descriptive; "
              "they do not account for architecture exploration, seed uncertainty or multiple comparisons."), "",
              "| Difference | Original delta [95% interval] | Fresh delta [95% interval] |", "|---|---:|---:|"]
    for key, label in [("good_minus_bad", "Good minus same-caption"), ("good_minus_initial", "Good minus initialization"),
                       ("good_minus_mpnet", "Good minus MPNet")]:
        cells = []
        for gallery in ["original", "fresh"]:
            result = study["comparisons"][gallery][key]
            cells.append(f"{100 * result['delta_recall1']:+.2f} [{100 * result['ci95'][0]:+.2f}, {100 * result['ci95'][1]:+.2f}]")
        lines.append(f"| {label} | {cells[0]} | {cells[1]} |")
    trained = [r for r in records if r["name"] in {"good", "bad"}]
    lines += ["", "## Compute and interpretation", "",
              (f"Six CPU runs completed 60 epochs / 480 updates each. Maximum reported peak memory per run was "
              f"{max(r['training']['peak_memory_bytes'] for r in trained) / 2**30:.2f} GiB. "
              "All work used the existing Windows/Python environment, CPU Torch and cached models. "
              "The uninterrupted first good/control pair each took about 16.5 minutes while other work ran. "
              "Later jobs resumed after a host interruption; their epoch wall times include a long suspension, "
              "and the last-invocation durations exclude earlier work, so neither is a clean total training benchmark. "
              "This does not reproduce the paper's 33M-parameter / 200-epoch training setup."), "",
              ("The trained text backbone starts from random weights, reuses the tokenizer vocabulary, and sees only the 5,000 training captions. "
              "Audio-JEPA stays frozen. Different captions of a recording approximate positive views; they do not establish matched audio/text "
              "positive kernels or identical latent states. Lower prediction loss alone does not establish better semantic retrieval. "
              "The random-initialization control is important because mean-pooled random token embeddings can preserve lexical overlap."), "",
              ("This result does not falsify the papers' broader hypothesis. It does not separate limited caption data, model size, "
              "training duration, checkpoint-selection policy, and mismatched audio/text positive views as possible causes. "
              "A larger matched-view pretraining study would be a new experiment, with a new untouched evaluation protocol."), "",
              (f"The exportable good-view model was selected on validation from seed {public['selected_good']['seed']}, "
              f"layer {selected_good['selected_representation']['layer']}, {selected_good['selected_representation']['pooling']} pooling, "
              f"with {selected_good['selected']['method']} parameter {selected_good['selected']['parameter']}. "
              f"Its original/fresh R@1 values are {100 * selected_good['test']['text_to_audio']['recall@1']:.1f}% / "
              f"{100 * selected_good['fresh_test']['text_to_audio']['recall@1']:.1f}%. "
              "This individual validation-selected run differs from the three-seed means above."), "",
              ("The selected good-view model can be exported for search, but model export is independent of whether it beats the baselines. "
              "No app default is changed based on a research label. Pretraining overlap remains unknown and the fresh gallery is from Clotho, "
              "so it is an internal generalization check, not a new-domain benchmark."), "",
              "![Matched training loss and checkpoint validation](assets/text-jepa-training.png)", "",
              ("Curves show final CLS + fixed ridge used for checkpoint selection. Final reported representation/map choices also use validation, "
              "so curve values need not equal the selected representation's score. "
              "See the [protocol and commands](text-jepa-experiments.md) and [machine-readable results](text-jepa-results.json)."), ""]
    (destination / "text-jepa-results.md").write_text("\n".join(lines), encoding="utf-8")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for seed, color in zip([7, 23, 42], ["#2563eb", "#d97706", "#059669"]):
        for view, style in [("good", "-"), ("bad", "--")]:
            history = read_json(root / f"{view}-seed{seed}/history.json")
            label = f"{view}, seed {seed}"
            axes[0].plot([r["epoch"] for r in history], [r["loss"] for r in history], style, color=color, label=label)
            val = [r for r in history if "validation_recall1" in r]
            axes[1].plot([r["epoch"] for r in val], [100 * r["validation_recall1"] for r in val], style, color=color)
    axes[0].set(xlabel="Epoch", ylabel="LeJEPA objective", title="Training loss (lower is better)")
    axes[1].axhline(11.8, color="#64748b", linestyle=":", label="MPNet baseline (11.8%)")
    axes[1].set(xlabel="Epoch", ylabel="Validation text → audio Recall@1 (%)", title="Checkpoint validation: final CLS + ridge")
    axes[0].legend(fontsize=8, ncol=2)
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=.15)
        ax.spines[["top", "right"]].set_visible(False)
    (destination / "assets").mkdir(exist_ok=True)
    fig.savefig(destination / "assets/text-jepa-training.png", dpi=160)
    plt.close(fig)
    print(destination / "text-jepa-results.md")


if __name__ == "__main__":
    main()
