# Checkpoint selection and MPNet adapter: CPU study v2

This protocol is fixed before scoring the newly reserved gallery. The existing Windows/Python/CPU Torch environment and cached models are retained. No full Audio-JEPA or MPNet encoder is updated. Dataset/model pretraining overlap remains unknown.

Registered local reserved-manifest SHA-256: `004de305b05397eabe146d89438b4229db1f6c2a8b32c2b2f1cd23f7a8ca8a9d`.

## Reservation and evaluation boundary

Reserve 200 deterministic Clotho evaluation sources excluding every original pilot source, every first-fresh-gallery source, all example-library sources and all ESC-50 metadata source IDs. Exclude duplicate audio content hashes too. Freeze membership and record input/output hashes under `artifacts/text-adapter-v2/reserved-provenance.json` before training starts. The original train/validation splits remain fixed. The original and first-fresh test galleries are regression data, not untouched evidence for this study.

Frozen encoder features may be precomputed into isolated holdout files without calculating retrieval scores. Training and validation selection take only original training/calibration and validation features; no reserved features are passed to them. Before scoring the reserved gallery, seal the model/checkpoint/representation/alignment choices and their hashes in `selection-lock.json`. Evaluation verifies the lock and never changes a choice based on test scores.

## Checkpoint correction

Rerun the original compact good-view text JEPA, seeds 7/23/42, width 96, two layers, batch 128, 60 epochs, learning rate 0.0005, original views/objective and original 5,000 training captions. At epochs 1/5/10/.../60 monitor final CLS, final mean, intermediate CLS/mean, embedding-layer mean, and projector separately. Save each representation's best checkpoint and the monitored epoch checkpoints. Fixed train-fitted ridge alpha 1 selects checkpoints per representation; the final map/representation uses the original validation-only grid. All representations are extracted in a shared forward pass. Report raw backbone/projector spectra and caption-to-caption validation retrieval with self excluded.

This preserves the original optimization trajectory while correcting which trained checkpoint is kept. Final representation ties retain the original order: increasing layer, CLS before mean where eligible, projector last; checkpoint ties retain the earlier checkpoint. It is not an ablation of a larger model, longer training or a different text augmentation recipe.

## Pretrained MPNet residual adapter

Cache normalized full-caption MPNet vectors once. Reuse the exact original cached training vectors where available. The larger corpus consists only of the existing 3,828 official training recordings / 19,140 captions; calibration remains the original 1,000 paired training recordings. Extra training-caption groups must not overlap validation or either examined or reserved test gallery.

Use an identity-initialized residual adapter `768 → 128 → 768`, GELU and dropout 0.1, followed by normalization. Its last residual layer starts at zero, so the initial adapter equals frozen MPNet. A separate `768 → 128 → 64` projector receives LeJEPA's prediction/SIGReg objective. Add a penalty on squared distance between normalized adapted and original MPNet vectors to preserve existing semantics. This is pretrained JEPA adaptation, not language learning from random weights.

Use two different whole captions per recording as global views; no token cropping or local views are claimed for cached vectors. Same-caption controls use the same caption twice with independent adapter dropout. Fixed settings: batch 128 recordings without replacement within each independently sampled batch, 900 updates, AdamW learning rate 0.001, 5% warmup/cosine decay, weight decay 0.05, gradient clipping 1, SIGReg weight 0.02 with 128 directions. Validate at step 0, step 1 and every 100 steps, using a train-fitted ridge alpha 1. The identity checkpoint is an eligible fallback.

Three seeds (7/23/42) for each predeclared arm:

- Whole training corpus, good views, preservation weight 1.0.
- Whole training corpus, good views, preservation weight 0.1.
- Whole training corpus, same-caption control, preservation weight 1.0.
- Original pilot captions only, good views, preservation weight 1.0.

The 900-update budget and validation schedule match across adapter arms. Choose the primary full-corpus preservation weight by mean validation retrieval across the three seeds, then freeze that choice. Report every arm, including null/negative outcomes and identity fallback selections. No additional search is triggered by reserved-test results.

## Comparisons and reporting

On the identical reserved 200-recording / 1,000-caption gallery compare frozen Audio-JEPA + MPNet, the previously selected small text JEPAs, corrected-checkpoint text JEPAs, all declared adapters, native CLAP and native FineLAP. Keep pretrained/native and newly trained methods distinct. Report both retrieval directions, R@1/5/10, recording-clustered confidence intervals and paired differences with candidates fixed. Three-seed averages do not establish seed-independent uncertainty; intervals are descriptive and not adjusted for multiple comparisons.

Export the validation-selected adapter with pinned base encoder identity and adapter/config/map hashes. Verify offline feature parity and actual indexing/search. Keep the app's default backend unchanged. Store data, weights and embeddings locally; commit code, protocol and small result summaries only.

## Reproduce with the existing local data and caches

From the repository root, reserve the gallery first, then start the independent training tasks. The adapter runner can start before corpus caching completes: its pilot arm uses existing vectors and its full-corpus arms wait for the verified cache. Keep numerical-library thread counts bounded; this study uses two threads for adapter/probe work and four for frozen encoder extraction / text training. Reduce concurrency if other applications leave little RAM available.

```powershell
.\.venv\Scripts\python.exe scripts/reserve_adapter_holdout.py
.\.venv\Scripts\python.exe scripts/cache_mpnet_corpus.py
.\.venv\Scripts\python.exe scripts/run_checkpoint_v2.py
.\.venv\Scripts\python.exe scripts/train_mpnet_adapter_study.py
.\.venv\Scripts\python.exe scripts/select_adapter_v2.py
.\.venv\Scripts\python.exe scripts/run_reserved_v2.py
```

The selection process waits for complete training records, performs validation-only choices, and verifies the corrected runs reproduce the original weights at their previously selected epochs. It then seals all choices. The reserved runner waits for that seal, reuses completed row caches, permits at most two frozen-encoder jobs, and finally evaluates the locked models. Re-running completed evaluation verifies provenance rather than changing or reselecting a model. Resume files are local/self-generated; portable model weights use safetensors.

For bounded parallel adapter training, run worker indices 0 and 1 in two separate processes, both with `--worker-count 2`. Each owns a disjoint set of seeds/arms; they never train models in shared Python threads. The default single process runs every arm. A small public `text-adapter-v2-sealed-choices.json` records the private lock digest, validation choices and asset hashes without local paths or test captions, and is published before reserved scores.
