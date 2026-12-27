# CPU checkpoint correction and MPNet adapter results

All model choices were sealed before scoring this new 200-recording / 1,000-caption Clotho gallery. Original pilot, first-fresh, example-library and all ESC-50 sources were excluded, together with prior content hashes. The gallery is new to this project's evaluations; upstream pretraining overlap remains unknown.

Primary adapter arm, chosen on mean validation score across three seeds: **full-good-p01**.

| Method | T→A R@1 | R@5 | R@10 | A→T R@1 |
|---|---:|---:|---:|---:|
| Previous small text JEPA | 3.33% | 12.83% | 21.80% | 4.83% |
| Corrected checkpoint selection | 3.47% | 13.57% | 22.70% | 5.67% |
| MPNet adapter · pilot captions · preserve 1 | 11.70% | 33.60% | 49.80% | 9.00% |
| MPNet adapter · full captions · preserve 1 | 11.80% | 33.80% | 50.30% | 9.67% |
| MPNet adapter · full captions · preserve 0.1 | 11.97% | 34.07% | 51.47% | 10.00% |
| MPNet adapter · same-caption control | 11.70% | 33.57% | 49.83% | 9.00% |
| Frozen Audio-JEPA + MPNet | 11.70% | 33.60% | 49.80% | 9.00% |
| Native CLAP | 34.40% | 70.20% | 81.50% | 43.50% |
| Native FineLAP | 38.00% | 72.50% | 85.20% | 49.00% |

Rows with trained models average seeds 7/23/42; native/frozen references are single fixed models. All methods share this gallery. These are not comparisons between scores from different test galleries.

## Paired comparisons

Differences are percentage points. Recording bootstrap keeps all five captions together and the candidate gallery fixed. Intervals are conditional on the observed seeds, descriptive, and not adjusted for multiple comparisons.

| Difference | Mean delta | 95% recording interval |
|---|---:|---:|
| Primary adapter minus frozen MPNet | +0.27 | [-0.57, +1.23] |
| Corrected checkpoints minus previous text JEPA | +0.13 | [-0.43, +0.67] |
| Full-corpus good views minus same-caption control | +0.10 | [-0.20, +0.43] |
| Full caption corpus minus pilot corpus, matched updates | +0.10 | [-0.30, +0.50] |
| Preservation 1 minus preservation 0.1 | -0.17 | [-0.93, +0.50] |

The study did not establish a clear adapter improvement over frozen MPNet: the paired interval includes zero.

Identity fallback was selected for **5 of 12** adapter runs under the fixed checkpoint probe. Such runs preserve MPNet and are not evidence of a learned improvement.

## What changed and what did not

The corrected text runs preserve the original optimizer trajectory: their weights were checked against the original selected epoch checkpoints. Each layer/pooling now keeps its own checkpoint. Any benefit is from retaining/selecting a different trained state rather than changing that text training recipe.

The adapter is pretrained MPNet plus a small identity-initialized residual, trained on whole-caption views. Full-corpus arms use 3,828 training groups / 19,140 captions, compared with 1,000 / 5,000 in the pilot arm. All adapter arms use the same 900 updates and validation schedule. Audio calibration remains 1,000 paired recordings. These counts exclude MPNet/Audio-JEPA pretraining and do not establish total training-data efficiency.

Training and inference used the existing CPU environment with bounded concurrency. Host suspensions affected epoch wall times, so no isolated throughput claim is made. No GPU or new hosted service was used. Weights and vectors remain local.

The exported adapter and corrected text model are chosen on validation, independently of their reserved scores. CLAP remains the app default. Export/search integration is a functional check, not a quality benchmark.

Exports are individual validation-selected runs, while the main table averages three seeds: `adapter-full-good-p01-seed42` (reserved T→A R@1 12.40%); `corrected-seed23` (reserved T→A R@1 3.80%).

![Reserved-gallery retrieval with recording intervals](assets/text-adapter-v2-retrieval.png)

Error bars resample recordings and average over the fixed observed seeds. See the [registered protocol](text-adapter-v2-protocol.md), [machine-readable results](text-adapter-v2-results.json), and [previous pilot](text-jepa-results.md).
