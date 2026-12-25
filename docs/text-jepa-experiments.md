# Good-view text JEPA research protocol

This experiment extends Sound Bridge's frozen Audio-JEPA/MPNet benchmark. It trains a new text encoder from random weights on the existing Clotho training captions. It does not retrain Audio-JEPA, and does not reproduce the full compute scale or matched audio/text positive kernels of the papers.

## Environment and feasibility

The existing Windows/Python 3.13 environment exposes 20 logical CPUs, approximately 32 GiB RAM, 365 GiB free disk, and PyTorch 2.15.0+cpu. CUDA is unavailable in this environment. Existing NumPy, Transformers, safetensors and cached tokenizer files suffice; no new environment or service is required. Model/data files stay local and excluded from Git.

A four-layer, 128-wide profile with 4.83M parameters ran real good-view training below 1 GiB peak process memory. The CPU study uses a smaller configuration selected by throughput profiling before evaluating its test scores. This resource adaptation must not be described as reproducing the paper's BERT-S/200-epoch GPU experiment.

## Fixed data and selection

- Use the original source/hash-disjoint pilot: 1,000 training, 200 validation, 200 test recordings, each with five captions. The original 200-recording test has already been examined, so comparisons there remain exploratory.
- Train using only the 5,000 training captions and their recording groups. Audio features are not used by the encoder loss. Caption grouping is supervision inherited from dataset annotation; it is not pair-free learning.
- A train-fitted ridge map with fixed alpha 1.0 measures validation retrieval every ten epochs, including the first and last. Highest validation T→A R@1 selects the checkpoint; no test caption enters training or checkpoint selection.
- After checkpoint selection, compare train-fitted ridge, rectangular Procrustes, and PCA + Procrustes dimensions 16/64/128/256 where feasible. Choose the map and representation using validation only, then report held-out retrieval, random-map and shuffled-pair controls.
- Keep random initialization, same-caption corruption (bad-view control), and different-caption (good-view) arms distinct. Good/bad runs use matched initialization, seeds, optimizer, architecture, corpus, updates and view count.
- A separate additional Clotho evaluation gallery will exclude all original pilot sources and the previously used example recordings. Its membership is frozen before scoring, and no checkpoint/map is selected using its results. This is a fresh internal holdout from the same dataset, not a new external domain or an audit of upstream pretraining data.

## Training objective and differences from the paper

The backbone is randomly initialized BERT with a learned projector. Only the existing MPNet tokenizer vocabulary is reused; no MPNet encoder weights initialize the model. Evaluation reads the backbone's CLS representation, with mean pooling and intermediate layers exposed for validation-selected ablations.

Good views sample distinct captions of a recording for the two global views, cycling a randomized caption order for subsequent local views. The control samples one caption and uses it for every view. Global/local contiguous spans retain 50–100%/15–50% of tokens, with 15% masking. Different captions can emphasize different events; this is a practical caption-view adaptation, not verified access to identical latent world states.

The prediction loss compares each view's projection to the mean of the two global projections. SIGReg is a per-view sliced Epps–Pulley statistic targeting a standard isotropic Gaussian: unit random directions, 17-point trapezoid integration on [0,3] doubled by symmetry, Gaussian integration weights, and the sample-count multiplier. Views are not flattened into one mixture for the Gaussian test. The combined loss is 0.98 × prediction + 0.02 × SIGReg. AdamW, weight decay 0.05, warmup/cosine learning rate and gradient clipping at 1 are used. Reduced projector sizes, random-direction counts and model depth are recorded in every run's config.

Epoch checkpoints preserve model/optimizer state plus both random generators. Local tests check deterministic epoch-boundary resume and fail if a test caption is tokenized by the trainer. Portable inference weights use safetensors; optimizer checkpoints are self-generated local PyTorch files.

## Diagnostics

Measure effective rank, participation ratio, singular spectra, biased linear CKA and mutual 10-NN overlap on train/validation. Include shuffled correspondences, since finite-sample geometry metrics have a nonzero baseline. The original cached embeddings are already unit-normalized; their norms cannot establish raw encoder isotropy. New text-JEPA embedding diagnostics are recorded before normalization. A collapsed representation must not be presented as a successful JEPA merely because its prediction loss falls.

## Sources

- [Proving and Improving the Platonic Representation Hypothesis with JEPAs](https://arxiv.org/abs/2610.39302) and its [official training/view code](https://github.com/galilai-group/prh-proof).
- [LeJEPA](https://arxiv.org/abs/2511.08544) and its [standalone SIGReg implementation](https://github.com/galilai-group/lejepa). The local loss follows the published equations without installing the upstream training framework.
- [The Platonic Representation Hypothesis](https://arxiv.org/abs/2405.07987) for neighborhood diagnostics; [Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) for functional validation, dimensionality and shuffled-map controls.

Training a good-view text JEPA alone does not satisfy the full theorem's assumptions for our frozen audio encoder. A useful outcome may be a measured improvement, a null result, or evidence that representation quality is the limiting factor.
