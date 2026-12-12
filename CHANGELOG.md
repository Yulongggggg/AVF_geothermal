# Changelog

## 1.3.0 — 12 December 2026

- Use the 512-mode GeoUNO for forward predictions, monitoring and inference.
- Include the two-stage training protocol and results for eight geothermal models.
- Update the 25 application cases, monitoring records and 96 NUTS chains.
- Compare six trained CO₂ models with the pretrained U-FNO pair using four benchmark metrics.
- Use the manuscript figures and keep the earlier data histories accessible as tags.

## 1.2.0 — 1 November 2026

- Provide the common 99-epoch trainer and current table evaluator for GeoUNO and six geothermal baselines.
- Add CO₂ data preparation, training and evaluation for the eight models in the benchmark comparison.
- Include the supplementary PCNO and conditional PNO training and evaluation programs with their component licences.
- Provide a finite-element reference case, original application source and fixed MOOSE version.
- Publish all 24 four-chain NUTS archives and the training-only prior-fit inputs on one Git LFS branch.
- Preserve selected checkpoints across interrupted training, and validate data and protocol identity when resuming.
- Bind evaluation caches to their inputs, model, precision and evaluation cohort.
- Verify chain identities and distinguish numerical reproduction from convergence diagnostics.
- Update the Source Data mapping, upstream benchmark attribution and reproduction instructions.
- Supply figure Source Data and an eight-file corpus manifest, including the PNO characterization inputs.

## 1.1.0 — final model, 15 October 2026

- Replace the application checkpoint with final resid64_p1 seed 20260915 (3,520,755 parameters).
- Port 99/44/22-epoch training, final evaluation and training resources.
- Update calibration, optimized layouts, 64 configurations and six four-chain NUTS results.
- Recompute 138 paper entries; mark incomplete uniform-protocol rows with dashes.
- Add the CO₂ field gallery, final artifacts on Git LFS, and saved-result verification.

## Unreleased (2026-10-08)

* Require a matching completion record and all four output hashes before skipping a batch task.
* Reject invalid shard and monitoring-configuration inputs instead of silently doing no work.
* Make NUTS verification check artifact hashes, report explicit pass/fail comparisons and return failure on
  mismatches or failed convergence diagnostics.
* Clarify public-access status, asset-free table checks and the 1,153 monitoring case files produced by the
  current registered configurations.

## Review corrections (2026-10-07)

* Use the geothermal operator name while retaining checkpoint/import compatibility.
* Package Source Data in installed wheels and update Table 1 to all three independent GeoUNO seeds.
* Validate extracted artifacts, MAP restart identity and training-resume source/runtime identity.
* Separate inference and forecasting time and evaluation counts.

## 1.0.0 (2026-10-05)

Initial code and artifact snapshot accompanying the manuscript *Joint operator learning for geothermal forecasting and
inference under uncertainty* (revision of 5 October 2026).

* `geouno` package: GeoUNO operator (POD1024 + 64 learned coordinate functions per field), physical input
  encoding, static Gaussian conditioning, posterior, MAP, ES-MDA, NUTS, forecast scores, monitoring geometries and
  A-optimal design, POD fitting and transfer training, inverse-prior fit; `geouno` command-line interface.
* Release assets `artifacts-v1`: checkpoint `ed043489...`, inverse-prior factor, 24 test reservoirs and one
  validation pilot, six-reservoir NUTS chains, prior-fit inputs, transfer parent `cf278e64...`.
* Frozen protocols, per-task reference scores (1,206 records) and Source Data of the manuscript tables.
* Provenance: original sources with hashes, archived NUTS runtime, bitwise equivalence verifier, release assembly.
* Static-only forecasts use the corrected member order.
