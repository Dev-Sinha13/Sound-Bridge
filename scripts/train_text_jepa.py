"""Train a text-only good-view JEPA or a matched single-caption corruption control."""
import argparse
from pathlib import Path

from sonic_bridge.research_data import cached_baseline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/clotho-pilot/manifest.jsonl"))
    parser.add_argument("--baseline-report", type=Path, default=Path("artifacts/clotho-pilot/jepa/report.json"))
    parser.add_argument("--baseline-cache", type=Path, default=Path("data/clotho/embedding-cache/jepa"))
    parser.add_argument("--features", type=Path, default=Path("artifacts/text-jepa/baseline-features.npz"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--views", choices=["good", "bad"], default="good")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--local-views", type=int, default=2)
    parser.add_argument("--slices", type=int, default=128)
    parser.add_argument("--validation-every", type=int, default=10)
    parser.add_argument("--max-steps", type=int, help="Smoke/profile only; use a separate output directory")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--joint-checkpoints", action="store_true", help="Monitor all layers, CLS/mean, and projector separately")
    args = parser.parse_args()
    print("Loading local PyTorch/Transformers training runtime", flush=True)
    from sonic_bridge.text_jepa import TextJepaConfig, train_text_jepa

    if not 1 <= args.threads <= 20 or args.epochs < 1 or args.batch_size < 2 or args.width % 4:
        parser.error("Need threads 1–20, positive epochs, batch >=2, and width divisible by four")
    print("Verifying source-disjoint baseline feature snapshot", flush=True)
    arrays, info = cached_baseline(args.manifest, args.baseline_report, args.baseline_cache, args.features)
    print("Training text-only JEPA", flush=True)
    config = TextJepaConfig(epochs=args.epochs, seed=args.seed, threads=args.threads, batch_size=args.batch_size,
                            width=args.width, layers=args.layers, local_views=args.local_views,
                            slices=args.slices, validation_every=args.validation_every)
    if args.joint_checkpoints:
        config.checkpoint_representations = ["-1_cls", "-1_mean", *[f"{layer}_{pool}" for layer in range(args.layers)
                                             for pool in ["cls", "mean"] if layer or pool != "cls"], "projector"]
        config.keep_epoch_checkpoints = True
    result = train_text_jepa(arrays, info, args.output, config, good=args.views == "good", resume=args.resume,
                             max_steps=args.max_steps, progress=lambda s: print(s, flush=True))
    print(result, flush=True)


if __name__ == "__main__":
    main()
