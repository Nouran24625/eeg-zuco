# EEG ZuCo project — rules for Claude Code

## Project
AID 427 New Trends in Data Science project (Nouran Ahmed Ahmed Ali Elshikh, ID 320230066):
"EEG Representation Learning for Brain Signal Decoding" on ZuCo 1.0 + 2.0 Normal Reading (30 subjects).
Brief: docs/EEG_project_description.pdf. Requires: preprocessing; >=2 representation approaches incl. one
SSL-trained/fine-tuned on ZuCo, compared with baselines; EEG->sentence decoding with a noise-input
control; signal-quality robustness (and whether quality info helps); unseen subjects and cross-dataset
transfer; final analysis.

## Notebook facts
- eeg_project_final_v2.ipynb runs ONLY on Google Colab (T4). Two passes: CPU data pass, then GPU pass
  ("GPU gate" cell). Everything persists in Google Drive MyDrive/eeg_project/ (processed_all/,
  results_all/, checkpoints, cache/). Every expensive step is cached and skipped if its file exists —
  keep this pattern for every new cell (FORCE_* flag to recompute).
- Cell "15a shared utilities" defines DATA, SPLITS, REPS, trial_mask, text_matrix, fit_head, metrics.
  SPLIT_MODE="blocked" is the headline split. New cells reuse these helpers.
- RUN_FAST=True halves epochs/seeds; final results use RUN_FAST=False.
- GPU time is scarce: prefer forward passes and CPU work; no long training.

## Hard rules
- Never weaken evaluation: test subjects/sentences never touch training; test-subject normalisation uses
  only label-free per-subject statistics; blocked split stays the headline.
- Every new representation/head is evaluated with ALL existing controls (noise input, shuffled pairs,
  length-only, trial-position), same seeds, same candidates.
- Report mean ± std over seeds, chance level, permutation p-values, Benjamini–Hochberg FDR.
- Never invent or hand-type numbers; tables/summaries are generated from saved CSVs.
- Markdown explanation before each new code cell, same style; new cells numbered 15e, 15f, ...
- Edit the .ipynb as JSON carefully, preserve other cells and outputs, validate with nbformat.
- Save usage: read only cell sources (strip outputs/images with a script), never load outputs.
- No Co-Authored-By trailers in commits.
