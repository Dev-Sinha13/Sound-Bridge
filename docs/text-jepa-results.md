# Text JEPA pilot results

Three CPU pilot seeds; original test exploratory, fresh same-dataset holdout. Paired intervals descriptive, no multiple-comparison correction; upstream pretraining overlap unknown.

All retrieval scores below are text-to-audio Recall@1, with 200 candidate recordings and five query captions per recording. For trained/random arms, the table gives the mean and range across seeds 7, 23 and 42. Trained checkpoints, representations and maps use validation selection; random initial checkpoints are fixed in advance. The original gallery was previously examined; the additional gallery excludes all original pilot and example-library sources and was frozen before scoring.

| Encoder / control | Original gallery | Fresh internal gallery |
|---|---:|---:|
| Audio-JEPA + good-view text JEPA | 2.57% (2.2–2.8%) | 2.10% (1.5–2.7%) |
| Audio-JEPA + same-caption text JEPA | 2.33% (2.1–2.7%) | 2.57% (2.1–2.9%) |
| Audio-JEPA + random text initialization | 2.10% (1.7–2.4%) | 2.27% (1.6–2.7%) |
| Audio-JEPA + MPNet | 7.9% | 9.1% |
| CLAP native | 35.0% | 36.8% |
| FineLAP native | 40.0% | 40.0% |

**The compact good-view model did not improve retrieval over MPNet.** Good versus same-caption intervals include zero on both galleries. The small original-gallery advantage over random initialization does not repeat on the fresh gallery. These results do not establish a practical benefit from good-view training under this model/data/compute budget.

## Paired comparisons

Differences are percentage points, averaged across the three matched seeds. Intervals resample recordings, keeping all captions together and the gallery fixed. They are conditional on these seeds and are descriptive; they do not account for architecture exploration, seed uncertainty or multiple comparisons.

| Difference | Original delta [95% interval] | Fresh delta [95% interval] |
|---|---:|---:|
| Good minus same-caption | +0.23 [-0.20, +0.67] | -0.47 [-0.97, +0.03] |
| Good minus initialization | +0.47 [+0.03, +0.90] | -0.17 [-0.60, +0.30] |
| Good minus MPNet | -5.33 [-7.97, -2.87] | -7.00 [-10.00, -4.27] |

## Compute and interpretation

Six CPU runs completed 60 epochs / 480 updates each. Maximum reported peak memory per run was 0.76 GiB. All work used the existing Windows/Python environment, CPU Torch and cached models. The uninterrupted first good/control pair each took about 16.5 minutes while other work ran. Later jobs resumed after a host interruption; their epoch wall times include a long suspension, and the last-invocation durations exclude earlier work, so neither is a clean total training benchmark. This does not reproduce the paper's 33M-parameter / 200-epoch training setup.

The trained text backbone starts from random weights, reuses the tokenizer vocabulary, and sees only the 5,000 training captions. Audio-JEPA stays frozen. Different captions of a recording approximate positive views; they do not establish matched audio/text positive kernels or identical latent states. Lower prediction loss alone does not establish better semantic retrieval. The random-initialization control is important because mean-pooled random token embeddings can preserve lexical overlap.

This result does not falsify the papers' broader hypothesis. It does not separate limited caption data, model size, training duration, checkpoint-selection policy, and mismatched audio/text positive views as possible causes. A larger matched-view pretraining study would be a new experiment, with a new untouched evaluation protocol.

The exportable good-view model was selected on validation from seed 23, layer 2, mean pooling, with ridge parameter 1.0. Its original/fresh R@1 values are 2.8% / 2.7%. This individual validation-selected run differs from the three-seed means above.

The selected good-view model can be exported for search, but model export is independent of whether it beats the baselines. No app default is changed based on a research label. Pretraining overlap remains unknown and the fresh gallery is from Clotho, so it is an internal generalization check, not a new-domain benchmark.

![Matched training loss and checkpoint validation](assets/text-jepa-training.png)

Curves show final CLS + fixed ridge used for checkpoint selection. Final reported representation/map choices also use validation, so curve values need not equal the selected representation's score. See the [protocol and commands](text-jepa-experiments.md) and [machine-readable results](text-jepa-results.json).
