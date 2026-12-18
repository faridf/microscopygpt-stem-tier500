# MicroscopyGPT C2DB STEM — $500-tier solution (lattice parameter *a*)

Reproducible, CPU-only solver for the **JARVIS-Leaderboard / CharacterizationBench**
benchmark \`AI-AtomGen-stem_a-c2db-test-mae\`: predict the in-plane lattice parameter
**a (Å)** of a 2D material from its simulated STEM image plus its chemical formula.

This repository contains the verified **Iteration 5** pipeline (\`final_pipeline.py\`).

## Results

| Metric | Value |
|---|---|
| **Held-out test MAE (352 samples)** | **0.01935 Å** |
| 5-fold CV MAE on train (3,155 samples, out-of-fold), arg-max selection | 0.02429 Å |
| 5-fold CV MAE on train, expected-MAE selection (the submitted variant) | 0.02489 Å |
| Test median absolute error | 0.0000 Å |
| Test exact (0.00 Å) | 67.6 % (238 / 352) |
| Test within ≤ 0.01 Å | 95.7 % |
| Test within ≤ 0.05 Å | 98.3 % |
| Compute | CPU only, no GPU, no pretrained model |

All numbers are reproduced end-to-end by \`./run.sh\` (see \`results/metrics.json\` and \`results/test_predictions.csv\`).

## Method overview

1. **2D ZNCC subpixel lattice extraction** (\`src/features_v2.py\`, \`src/extract_v3.py\`).
   The 256×256 STEM image is analysed with FFT peaks and 2D zero-mean normalised
   cross-correlation template matching; peak positions are refined to subpixel accuracy
   with a quadratic fit. This yields the primitive lattice vectors (row/column and
   oblique *u*/*v* bases), lattice type (hexagonal / square / rectangular / centred),
   Z-contrast statistics and a set of **candidate lengths** for *a* (primitive vectors,
   diagonals, 2×, ½×, √2, √3 multiples, sub-lattice vectors…). A 48-dim
   scale/rotation-invariant image descriptor (intensity histogram + radial FFT profile)
   is added.
2. **Folded unit-cell / composition features.** The chemical formula parsed from the
   question gives stoichiometry, element, covalent-radius, electronegativity, group and
   estimated cell-area features, which relate the observed image periodicities to the
   conventional/primitive cell (e.g. whether *a* equals a primitive vector, its double,
   or a √2/√3 supercell multiple).
3. **Out-of-fold prototype k-NN.** Each sample is embedded as a normalised
   geometry + chemistry + image-descriptor prototype. For K = 3 and 10 nearest training
   prototypes (with stoichiometry / lattice-type bonuses) the pipeline derives k-NN
   estimates of *a*, Vegard-like radius-scaled estimates and ratios *a*/L. Training
   samples use leave-one-out neighbours; smoothed target-encoded priors by
   formula/stoichiometry/lattice type are also leave-one-out on the training side.
4. **4-model × 3-seed GBDT ensemble.** A direct LightGBM + XGBoost MAE regressor gives a
   coarse prediction; per-candidate features then feed four rankers/classifiers
   (XGBoost & LightGBM binary "is-correct-candidate" classifiers and XGBoost & LightGBM
   LambdaRank/NDCG rankers). The final model is bagged over 3 seeds (12 rankers).
5. **Expected-MAE candidate selection.** Candidate probabilities from the ensemble are
   combined, and the chosen candidate is the one minimising the probability-weighted
   expected absolute error over the candidate set (instead of plain arg-max). Blank /
   1-D images fall back to the direct regressor. Predictions are rounded to 0.01 Å,
   matching the label precision.
6. **Pixel-scale calibration.** A small multiplicative correction of the nominal
   0.05 Å/pixel scale is estimated from training samples whose label equals a primitive
   vector — inside each CV fold for CV, and on the full train split for the final model.

## Zero-leakage guarantee

- Training (feature statistics, pixel-scale calibration, priors, k-NN prototypes,
  GBDT fits) uses **only \`train.parquet\` (3,155 samples)**.
- In 5-fold CV, every fold calibrates the scale, builds priors / k-NN and fits models on
  its own training folds only; validation folds are predicted out-of-fold.
- For test inference, \`test.parquet\` is read with **only the \`id\`, \`image\` and
  \`question\` columns** — the test \`answer\` column is not loaded. Test features use
  only each test image and its question.
- Test predictions are finalised and written to disk **before** the test \`answer\`
  column is read. The test targets are then used **only** to compute and print the
  evaluation MAE / breakdown and to fill the \`target\` column required by the
  leaderboard CSV format. They never influence feature extraction, scaling, k-NN,
  priors, model fitting or candidate selection.

## Reproduce

Requirements: Linux/macOS, Python ≥ 3.10 (developed on Python 3.12.16), ~4 GB RAM, internet
access to download the data (~125 MB) on the first run.

\`\`\`bash
git clone https://github.com/faridf/microscopygpt-stem-tier500.git
cd microscopygpt-stem-tier500
./run.sh
\`\`\`

\`run.sh\` (\`set -euo pipefail\`):
1. creates \`.venv\` and installs \`requirements.txt\` (or uses \`PYTHON_BIN=/path/to/python ./run.sh\`
   if you already have an environment with the requirements);
2. runs \`scripts/download_data.py\`, which downloads \`train.parquet\` and \`test.parquet\`
   from the Hugging Face dataset [\`knc6/microscopygpt-c2db-stem\`](https://huggingface.co/datasets/knc6/microscopygpt-c2db-stem)
   into \`data/\` (skipped if present; SHA-256 verified);
3. runs \`src/final_pipeline.py\` **from scratch**: feature extraction on train and test,
   5-fold CV, 3-seed full-train fit, test inference and evaluation;
4. writes \`results/\` and builds the leaderboard submission in \`submission/\`.

Set \`N_JOBS\` to change the number of parallel feature-extraction workers (default 8).
Expected runtime: roughly 5 minutes on an otherwise idle 8-core CPU. The verification run on a
shared, heavily loaded machine took ≈ 22.5 minutes wall-clock (most of it in the 5-fold CV and the
3-seed full-train fit).

Expected output (last lines):

\`\`\`
CV Argmax        | MAE=0.02429 A | ...
CV ExpMAE        | MAE=0.02489 A | ...
...
5-fold CV MAE (train, out-of-fold, ExpMAE): 0.02489 A
Held-out TEST MAE (352 samples, ExpMAE):   0.01935 A
  median error 0.0000 A | exact 0.00 A: 67.6% (238/352) | <=0.01 A: 95.7% | <=0.05 A: 98.3%
\`\`\`

Note: gradient-boosting results can differ in the last digits across platforms / library
builds / thread counts; the committed predictions were produced with the pinned versions
in \`requirements.txt\`.

## Repository layout

\`\`\`
.
├── run.sh                      # one-command end-to-end reproduction
├── requirements.txt            # pinned dependencies
├── scripts/
│   └── download_data.py        # downloads + verifies train/test parquet from Hugging Face
├── src/
│   ├── final_pipeline.py       # Iter-5 pipeline: CV, full fit, test inference, submission packaging
│   ├── extract_v3.py           # feature extraction + 48-dim image descriptor
│   └── features_v2.py          # ZNCC subpixel lattice extraction, candidate lengths, formula features
├── results/
│   ├── test_predictions.csv    # id,target,prediction for the 352 test samples (committed)
│   └── metrics.json            # CV / test metrics of the committed run
├── submission/                 # JARVIS-Leaderboard contribution files (committed)
│   ├── AI-AtomGen-stem_a-c2db-test-mae.csv.zip
│   ├── metadata.json
│   └── run.sh
├── data/                       # downloaded (git-ignored)
└── cache/                      # intermediate feature cache (git-ignored)
\`\`\`

## JARVIS-Leaderboard submission

\`submission/\` follows the layout of a \`jarvis_leaderboard/contributions/<team>/\` folder:

- \`AI-AtomGen-stem_a-c2db-test-mae.csv.zip\` — zip containing a single CSV
  \`AI-AtomGen-stem_a-c2db-test-mae.csv\` with columns \`id,target,prediction\` and all 352 test IDs;
- \`metadata.json\` — model name, team, software/hardware, project URL, etc.;
- \`run.sh\` — regenerates the submission by running the top-level \`./run.sh\`.

To submit, copy the contents of \`submission/\` into
\`jarvis_leaderboard/contributions/<your_team_name>/\` in a fork of
[atomgptlab/jarvis_leaderboard](https://github.com/atomgptlab/jarvis_leaderboard) and open a pull request
(fill in \`author_email\` in \`metadata.json\`).

## Data

Dataset: [\`knc6/microscopygpt-c2db-stem\`](https://huggingface.co/datasets/knc6/microscopygpt-c2db-stem)
(train 3,155 / test 352 simulated STEM images of C2DB 2D materials). The data is not
redistributed in this repository.
