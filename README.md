# EEG Representation Learning for Language Decoding (ZuCo 1.0 + 2.0)

**Student:** Nouran Ahmed Ahmed Ali Elshikh, ID 320230066
**Course:** AID 428 New Trends in AI, E-JUST (B.Sc. Computer Science and IT, AI and Data Science)

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nouran24625/eeg-zuco/blob/master/eeg_project_final_v2.ipynb)

## Question

Can EEG recorded while people read tell us **which sentence** they were reading, for **people the model
has never seen**, once every shortcut that does not come from the brain is controlled for?

The project compares a hand-crafted baseline, three frozen EEG foundation models, one model fine-tuned on
ZuCo with self-supervision, and word-level EEG aligned to eye fixations. Every result is tested against
controls that contain no EEG content (noise input, shuffled pairs, sentence length, position in the
session), with permutation tests and Benjamini-Hochberg FDR correction.

**Short answer: no.** None of the 160 EEG settings decodes the sentence above chance, or better than the
noise control, after correction. The controls explain why earlier, more positive-looking numbers appeared:
session order and sentence length. What the representations do encode, very strongly, is **who** is reading.
The numbers are in [Results](#results).

## Data

- **ZuCo 1.0 and ZuCo 2.0, Normal Reading task** (OSF), all available subjects: 12 in ZuCo 1 and 18 in ZuCo 2.
  The notebook downloads each subject's file, caches what it needs on Google Drive and deletes the raw file.
- After filtering (trials shorter than 2 s or with too much missing EEG are dropped), cell 15a reports:
  - ZuCo 1: 3256 trials, 300 sentences;
  - ZuCo 2: 5447 trials, 343 sentences.
- **Subjects:** test ZPH and ZKH (ZuCo 1) and YRH (ZuCo 2); validation ZMG and YDR; all others train.
- **Sentences (blocked split):** 5 contiguous held-out blocks with buffer sentences on each side.
  ZuCo 1 has 200 train and 60 test sentences, ZuCo 2 has 238 train and 65 test sentences.

## Pipeline

1. **Checks (P1, P2):** both `.mat` formats, reading time against sentence length, and a physical check
   that channel correlation falls with electrode distance. The 105-channel EGI montage is mapped to 19
   standard 10-20 positions for the foundation models.
2. **Preprocessing (P2):** NaN interpolation, 0.5-45 Hz band-pass, 50 Hz notch, 500 to 200 Hz, the first
   2 s of each sentence, per-trial robust z-score, six signal-quality metrics saved per trial.
3. **Representations:**

   | Name | What it is | Size |
   |---|---|---|
   | A | Log band power, 5 bands x 105 channels | 525 |
   | B | Frozen **CBraMod**, 19 channels, mean over patches | 3800 |
   | C | CBraMod **fine-tuned on ZuCo** with masked-patch self-supervision (P4) | 3800 |
   | D | Word-level EEG locked to eye fixations (ZuCo band power per fixated word) | 840 |
   | E | Frozen **LaBraM**, 19 channels | 3800 |
   | F | Frozen **EEGPT**, 19 channels at 256 Hz (embedded on a Mac, `scripts/eegpt_embed_mac.py`) | 2048 |
   | `_ea` | A, B, E and F with per-subject **Euclidean Alignment** (label-free whitening) | same |

4. **Decoding (P5, 15c, 15d, 15h):** EEG is mapped into the space of a frozen sentence encoder
   (`all-MiniLM-L6-v2`) and every test sentence is ranked. Heads: an MLP trained with a CLIP-style
   contrastive loss (P5), and a closed-form ridge map (15h), scored with cosine and with CSLS.
   Pipelines: baseline and per-subject normalised. Settings: single trial and averaged over readers.
5. **Probes (15g):** what each representation encodes: subject ID, session position, sentence length, and at
   word level content vs function word, word length and word frequency.
6. **Robustness (P6, 16b):** Gaussian noise and channel dropout, natural signal quality, quality-aware heads.
7. **Generalisation (P7, 17b-17d):** seen vs unseen subjects, cross-dataset transfer, trial-position and
   random-vs-blocked diagnostics, and leave-subjects-out cross-validation (15h).
8. **Final tables (18, 15i):** the master table, figures and the key numbers, generated only from saved CSVs.

## Evaluation and controls

- **Headline protocol:** the head is trained on train subjects x train sentences only, and tested on
  **unseen subjects x unseen sentences**. Candidates are all test sentences of the dataset.
- **Controls, with the same head, seeds and candidates:**
  - **noise input:** Gaussian noise passed through the same encoder and pipeline;
  - **shuffled pairs:** EEG paired with the wrong sentences in training;
  - **length-only:** sentence length alone;
  - **trial position:** position in the session alone;
  - at word level, **fixation measures only** (eye tracking without EEG).
- **Statistics:** MRR and 2-vs-2 accuracy with chance levels, label-permutation p-values, a paired
  sign-flip test of EEG against the noise control (sentence as the unit), and one Benjamini-Hochberg family
  over all EEG-vs-chance, EEG-vs-noise and leave-subjects-out tests.
- **A result counts only if** EEG beats chance after FDR, beats the noise control on the same queries after
  FDR, and beats the length-only and trial-position controls.

## Results

All numbers below are generated by `scripts/build_readme_results.py` from the files in `results/`,
which the notebook wrote. Nothing in this section is typed by hand.

<!-- RESULTS:START -->
### Headline
- **Sentence retrieval:** 160 EEG settings were tested (10 representations x 2 heads x 2 pipelines x 2 settings x 2 datasets). After Benjamini-Hochberg correction over one family of 368 tests, **0** beat chance and **0** beat the noise-input control.
- **Leave-subjects-out CV:** 0 of 48 pooled EEG-vs-noise tests are significant with EEG better.

### Best single-trial setting per dataset
Unseen subjects x unseen sentences, blocked split, ridge head (closed form, so one value per setting). This is the strongest row of each dataset, and it still does not survive correction.

| dataset | representation | head | pipeline | EEG MRR | chance | noise input | length-only | trial position | p (vs chance) | q (vs chance) | p (vs noise) | q (vs noise) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| zuco1 | B: Frozen CBraMod | ridge + CSLS | subject-normalized | 0.122 | 0.078 | 0.071 | 0.104 | 0.083 | 0.006 | 0.957 | 0.024 | 0.957 |
| zuco2 | F_ea: EEGPT + EA | ridge + cosine | baseline | 0.117 | 0.073 | 0.079 | 0.080 | 0.091 | 0.023 | 0.957 | 0.052 | 0.957 |

### Every representation (master table, 8 settings each per dataset)

| dataset | representation | settings | best EEG MRR | chance | uncorrected p<0.05 vs chance | lowest q vs chance | lowest q vs noise |
|---|---|---|---|---|---|---|---|
| zuco1 | A: Band-power | 8 | 0.082 | 0.078 | 0 | 0.957 | 0.957 |
| zuco1 | A_ea: Band-power + EA | 8 | 0.091 | 0.078 | 0 | 0.957 | 0.957 |
| zuco1 | B: Frozen CBraMod | 8 | 0.122 | 0.078 | 4 | 0.957 | 0.957 |
| zuco1 | B_ea: Frozen CBraMod + EA | 8 | 0.075 | 0.078 | 0 | 0.957 | 0.957 |
| zuco1 | C (v1, SSL saw test-sentence EEG) | 8 | 0.071 | 0.078 | 0 | 0.957 | 0.957 |
| zuco1 | D: Word-level fixation EEG | 8 | 0.112 | 0.078 | 2 | 0.957 | 0.957 |
| zuco1 | E: Frozen LaBraM | 8 | 0.071 | 0.078 | 0 | 0.957 | 0.957 |
| zuco1 | E_ea: LaBraM + EA | 8 | 0.076 | 0.078 | 0 | 0.957 | 0.957 |
| zuco1 | F: Frozen EEGPT | 8 | 0.069 | 0.078 | 0 | 0.957 | 0.957 |
| zuco1 | F_ea: EEGPT + EA | 8 | 0.097 | 0.078 | 0 | 0.957 | 0.957 |
| zuco2 | A: Band-power | 8 | 0.112 | 0.073 | 1 | 0.957 | 0.957 |
| zuco2 | A_ea: Band-power + EA | 8 | 0.093 | 0.073 | 0 | 0.957 | 0.957 |
| zuco2 | B: Frozen CBraMod | 8 | 0.087 | 0.073 | 0 | 0.957 | 0.957 |
| zuco2 | B_ea: Frozen CBraMod + EA | 8 | 0.110 | 0.073 | 1 | 0.957 | 0.957 |
| zuco2 | C (v1, SSL saw test-sentence EEG) | 8 | 0.076 | 0.073 | 0 | 0.957 | 0.957 |
| zuco2 | D: Word-level fixation EEG | 8 | 0.071 | 0.073 | 0 | 0.957 | 0.957 |
| zuco2 | E: Frozen LaBraM | 8 | 0.072 | 0.073 | 0 | 0.957 | 0.957 |
| zuco2 | E_ea: LaBraM + EA | 8 | 0.093 | 0.073 | 0 | 0.957 | 0.957 |
| zuco2 | F: Frozen EEGPT | 8 | 0.088 | 0.073 | 1 | 0.957 | 0.957 |
| zuco2 | F_ea: EEGPT + EA | 8 | 0.117 | 0.073 | 1 | 0.957 | 0.957 |

### Why the split is blocked: random vs blocked sentence split (MLP head, seeds 0-2, MRR mean ± sd)
With a random 80/20 split, the trial-position control alone (no EEG at all) scores far above chance, because every subject reads the sentences in almost the same order. The blocked split removes that shortcut.

| dataset | split | setting | chance | A: Band-power | B: Frozen CBraMod | C: SSL-fine-tuned CBraMod | Trial position only (control) |
|---|---|---|---|---|---|---|---|
| zuco1 | blocked | seen subjects | 0.078 | 0.081 ± 0.002 | 0.081 ± 0.003 | 0.076 ± 0.000 | 0.116 ± 0.001 |
| zuco1 | blocked | unseen subjects | 0.078 | 0.069 ± 0.004 | 0.089 ± 0.014 | 0.061 ± 0.004 | 0.102 ± 0.000 |
| zuco1 | random | seen subjects | 0.078 | 0.116 ± 0.009 | 0.076 ± 0.002 | 0.082 ± 0.006 | 0.181 ± 0.008 |
| zuco1 | random | unseen subjects | 0.078 | 0.069 ± 0.005 | 0.071 ± 0.013 | 0.067 ± 0.013 | 0.174 ± 0.007 |
| zuco2 | blocked | seen subjects | 0.070 | 0.079 ± 0.001 | 0.076 ± 0.004 | 0.079 ± 0.005 | 0.067 ± 0.002 |
| zuco2 | blocked | unseen subjects | 0.070 | 0.078 ± 0.004 | 0.054 ± 0.014 | 0.069 ± 0.010 | 0.071 ± 0.001 |
| zuco2 | random | seen subjects | 0.070 | 0.100 ± 0.003 | 0.078 ± 0.002 | 0.076 ± 0.001 | 0.148 ± 0.005 |
| zuco2 | random | unseen subjects | 0.070 | 0.071 ± 0.020 | 0.080 ± 0.021 | 0.065 ± 0.007 | 0.174 ± 0.008 |

### What the representations encode: subject-ID probe (balanced accuracy, EEG)
Chance: zuco1 0.111, zuco2 0.062. Subject identity dominates every representation; per-subject normalisation removes it.

| representation | zuco1 baseline | zuco1 subject-normalized | zuco2 baseline | zuco2 subject-normalized |
|---|---|---|---|---|
| A: Band-power | 0.993 | 0.062 | 0.964 | 0.017 |
| B: Frozen CBraMod | 0.760 | 0.006 | 0.855 | 0.005 |
| C: SSL-fine-tuned CBraMod | 0.810 | 0.058 | 0.828 | 0.029 |
| D: Word-level fixation EEG | 1.000 | 0.152 | 1.000 | 0.023 |
| E: Frozen LaBraM | 0.968 | 0.011 | 0.985 | 0.001 |
| E_ea: LaBraM + EA | 0.708 | 0.011 | 0.701 | 0.004 |
| A_ea: Band-power + EA | 0.976 | 0.129 | 0.948 | 0.013 |
| B_ea: Frozen CBraMod + EA | 0.583 | 0.004 | 0.497 | 0.000 |
| F: Frozen EEGPT | 0.796 | 0.045 | 0.790 | 0.027 |
| F_ea: EEGPT + EA | 0.778 | 0.042 | 0.635 | 0.039 |

### Word level: content vs function word, word length, word frequency (baseline pipeline)
Balanced accuracy for content vs function word, R² for the other two. EEG has to add something on top of the eye-tracking measures to count.

| dataset | task | chance | EEG | Control: fixation measures only | EEG + fixation measures | Control: noise input |
|---|---|---|---|---|---|---|
| zuco1 | content vs function word | 0.500 | 0.518 | 0.618 | 0.651 | 0.506 |
| zuco1 | word length (letters) | 0.000 | -0.011 | 0.112 | 0.096 | -0.001 |
| zuco1 | word frequency (Zipf) | 0.000 | 0.002 | 0.149 | 0.158 | -0.000 |
| zuco2 | content vs function word | 0.500 | 0.523 | 0.545 | 0.545 | 0.466 |
| zuco2 | word length (letters) | 0.000 | -0.007 | 0.049 | 0.050 | -0.007 |
| zuco2 | word frequency (Zipf) | 0.000 | -0.001 | 0.069 | 0.073 | -0.001 |

<details><summary>Generated key numbers (cell 15i, <code>results/final_key_numbers_blocked.md</code>)</summary>

## Key numbers (generated from the result CSVs; blocked split)

- Retrieval tests in the master table: 160 EEG settings (representation × head × pipeline × setting). Above chance after BH-FDR (one family of 368 tests): 0. Better than the noise-input control after BH-FDR (paired): 0 (of 0 with q < 0.05).
- zuco1, single trial, best EEG setting by MRR − chance: B: Frozen CBraMod, ridge + CSLS, subject-normalized: MRR 0.122 vs chance 0.078, noise input 0.071, length-only 0.104; p_perm 0.00599 (q 0.957), paired p vs noise 0.0241 (q 0.957).
- zuco2, single trial, best EEG setting by MRR − chance: F_ea: EEGPT + EA, ridge + cosine, baseline: MRR 0.117 vs chance 0.073, noise input 0.079, length-only 0.080; p_perm 0.023 (q 0.957), paired p vs noise 0.0522 (q 0.957).
- Leave-subjects-out CV (every subject tested once, ridge): 0 of 48 pooled EEG-vs-noise tests significant with EEG better (BH, same family). Largest difference: zuco1, D: Word-level fixation EEG, ridge + cosine, subject-normalized: MRR 0.091 vs noise 0.073 over 663 queries / 60 sentences (p 0.146, q 0.957).
- Subject ID from held-out trials of the training subjects (chance 0.111 or as listed per dataset): baseline balanced accuracy ranges 0.497–1.000 across representations; after per-subject normalisation 0.000–0.152.
- session position on unseen subjects (R²): best EEG A_ea: Band-power + EA (zuco2) 0.226 (q 0.0044); length-only control 0.169.
- sentence length (words) on unseen subjects (R²): best EEG D: Word-level fixation EEG (zuco1) 0.006 (q 0.14); length-only control 0.465.
- Word level, zuco1, content vs function word: EEG 0.518, fixation measures only 0.618, EEG + fixation 0.651, noise 0.506, chance 0.500.
- Word level, zuco2, content vs function word: EEG 0.523, fixation measures only 0.545, EEG + fixation 0.545, noise 0.466, chance 0.500.
- Word level, zuco1, word length (letters): EEG -0.011, fixation measures only 0.112, EEG + fixation 0.096, noise -0.001, chance 0.000.
- Word level, zuco2, word length (letters): EEG -0.007, fixation measures only 0.049, EEG + fixation 0.050, noise -0.007, chance 0.000.
- Word level, zuco1, word frequency (Zipf): EEG 0.002, fixation measures only 0.149, EEG + fixation 0.158, noise -0.000, chance 0.000.
- Word level, zuco2, word frequency (Zipf): EEG -0.001, fixation measures only 0.069, EEG + fixation 0.073, noise -0.001, chance 0.000.
- Representation robustness: see Table 3b/3c of cell 18 (162 rows in p6b).
- Cross-dataset (17c), mean MRR: zuco2→zuco1 cross-dataset [A: Band-power (EEG)] 0.113; zuco2→zuco1 cross-dataset [Control: shuffled pairs] 0.072; zuco2→zuco1 cross-dataset [Control: noise input] 0.067; zuco2→zuco1 cross-dataset [Control: trial position only] 0.060; zuco1→zuco2 cross-dataset [A: Band-power (EEG)] 0.106; zuco1→zuco2 cross-dataset [Control: shuffled pairs] 0.085; zuco1→zuco2 cross-dataset [Control: noise input] 0.081; zuco1→zuco2 cross-dataset [Control: trial position only] 0.090; zuco1→zuco1 within-dataset [A: Band-power (EEG)] 0.069; zuco1→zuco1 within-dataset [Control: shuffled pairs] 0.074; zuco1→zuco1 within-dataset [Control: noise input] 0.072; zuco1→zuco1 within-dataset [Control: trial position only] 0.102; zuco2→zuco2 within-dataset [A: Band-power (EEG)] 0.078; zuco2→zuco2 within-dataset [Control: shuffled pairs] 0.064; zuco2→zuco2 within-dataset [Control: noise input] 0.069; zuco2→zuco2 within-dataset [Control: trial position only] 0.071

Limitations generated from the run settings:
- C is v1: its SSL fine-tuning (P4) saw the EEG of the train subjects reading the test sentences.
- RUN_FAST = True; seeds [0, 1, 2]; test subjects per dataset: zuco1 2, zuco2 1.

</details>
<!-- RESULTS:END -->

### What this means

- **Sentence decoding from EEG does not survive the controls on unseen subjects.** A few settings reach
  an uncorrected p below 0.05, which is what chance alone produces among this many tests, and none
  survives FDR or beats the noise control. The leave-subjects-out check, which tests every subject once,
  finds nothing either.
- **Session order was the trap.** With a random sentence split, position in the session alone retrieves
  sentences far above chance, because all subjects read in almost the same order. The blocked split is
  the headline for that reason.
- **The representations encode the reader.** Subject identity is decoded far above chance from every
  representation, and per-subject normalisation removes it. Euclidean Alignment lowers it for CBraMod and
  LaBraM, but no EA variant gives a decoding gain that survives correction.
- **At word level, the information is in the eye movements.** Fixation measures alone predict content vs
  function words, word length and frequency. EEG alone is at chance, and adding EEG to the fixation
  measures adds little or nothing.

## Figures

| | |
|---|---|
| ![Forest plot](results/figures/p8_forest_heads_blocked.png) | ![Probe heatmap](results/figures/p8_probe_heatmap_baseline_blocked.png) |
| MRR above chance for every representation and head, against the range of all controls | Linear probes, baseline pipeline (* = BH q < 0.05) |
| ![EA effect](results/figures/p8_ea_effect_blocked.png) | ![Word level](results/figures/p5d_wordlevel_blocked.png) |
| Euclidean Alignment: subject-ID accuracy against unseen-subject MRR | Word-level D against sentence-level A (2-vs-2) |

More figures in [`results/figures/`](results/figures/): preprocessing and channel checks (P1, P2), the SSL
loss curve (P4), robustness curves (P6, 16b), the probe heatmap after normalisation, the P5 main results
(MLP head, A-C) and an example trial.

## Limitations

- **C is version 1.** Its self-supervised fine-tuning saw the EEG of the training subjects reading the test
  sentences (no labels, no test subjects). Its rows are labelled "C (v1, SSL saw test-sentence EEG)".
  The clean retrain was not run.
- **Few fixed test subjects:** 2 in ZuCo 1 and 1 in ZuCo 2. The leave-subjects-out CV covers every
  subject, but only with the ridge head.
- **`RUN_FAST = True`:** the SSL fine-tuning (P4) and the P6 robustness seeds used the shortened
  settings. The MLP heads use seeds 0, 1 and 2. The ridge head in the master table is closed form, so it
  has one value per setting and no seed spread.
- **The MLP pass of 15h was not run**, so the master table holds the ridge heads; the MLP head appears in
  P5, 15c and the random-vs-blocked table.
- **Short window:** every encoder sees the same 2 s of preprocessed EEG, shorter than most sentences, with
  no model-specific rescaling.
- **EEGPT** embeddings were computed on Apple MPS outside Colab; `results/eegpt_manifest.json` records the
  environment and that each file has one row per trial.
- E and F were not run through the P6 noise and dropout degradations.

## How to run (Google Colab)

1. Open the notebook with the Colab badge above and choose **File > Save a copy in Drive**. Work in the copy,
   because a notebook opened from GitHub does not keep its outputs. Everything the notebook writes goes to
   `MyDrive/eeg_project/` in your Google Drive.
2. **Pass 1, data (CPU runtime):** Runtime > Change runtime type > CPU, then Runtime > Run all. It downloads all
   30 subjects from OSF, preprocesses and caches them, and stops on purpose at the **GPU gate** cell with
   "DATA IS READY".
3. **Pass 2, models and results:** do not use Run all again, because cell 4b would restart the downloads.
   Run the setup cells 1, 2, 2b and 3, then the cells after the gate by name (Ctrl+F or Cmd+F for `# ===`), in
   this order: 15a, 15c, 15d, 15e, 15g, 15h, 18, 15i. A GPU is used when there is one; the cells also run on CPU.
   Every expensive step is cached, so after a disconnect you re-run the setup cells and continue.
   Leave the `FORCE_*` flags, `SPLIT_MODE`, `SUBJECT_SET` and `RUN_FAST` as they are.
4. **EEGPT (F) on a Mac,** before 15e: download `zuco1_sentences.npz`, `zuco2_sentences.npz` and
   `splits_blocked.json` from `MyDrive/eeg_project/data/processed_all/` into `~/eeg_data/processed_all/`.
   In a recent Python environment (the macOS `python3` 3.9 is too old for braindecode 1.8.1), run

   ```bash
   pip install "braindecode[hub]==1.8.1" torch scipy mne safetensors huggingface_hub
   python scripts/eegpt_embed_mac.py --data ~/eeg_data/processed_all --out ~/eeg_data/eegpt_upload
   ```

   and upload the 9 files it writes to `MyDrive/eeg_project/results_all/`. Cell 15e checks that they match the
   notebook's trial order.
5. Cell **15i** rebuilds the master table, the figures and `final_key_numbers_blocked.md` from the saved CSVs.
   Copy those files into `results/` and run `python scripts/build_readme_results.py` to refresh this README.

## Report and slides

`report/` builds the written report (`EEG_ZuCo_Report.docx`) and the discussion slides
(`EEG_ZuCo_Slides.pptx`). Every number and chart in them is read from `results/`, so they stay in step
with the notebook. Cover details are in `report/meta.yaml`; the slide colours and fonts are in
`report/theme.yaml` and can be swapped there.

```
pip install -r report/requirements.txt
python report/build_report.py
python report/build_slides.py
```

## Repository layout

```
eeg_project_final_v2.ipynb      executed Colab notebook (all phases, with outputs)
results/
  master_table_blocked.csv/.xlsx     one row per dataset x representation x head x pipeline x setting
  final_key_numbers_blocked.md       generated key numbers (cell 15i)
  final_tables_blocked.xlsx          Tables 1-7 (cell 18)
  p5*_blocked.csv                    decoding, improvements, word level, probes, heads, paired tests, LOSO
  p6*_blocked.csv                    robustness and signal quality
  p7*_blocked.csv                    generalisation, trial-position, cross-dataset, random vs blocked
  eegpt_manifest.json, foundation_check.json
  figures/                           all figures written by the notebook
scripts/
  eegpt_embed_mac.py                 EEGPT embeddings (representation F)
  build_readme_results.py            fills the Results section of this README from results/
docs/
  PLAN.md                            design notes
report/
  build_report.py, build_slides.py   build the report (.docx) and slides (.pptx) from results/
  common.py, meta.yaml, theme.yaml   shared loaders and charts, cover details, slide theme
  figures/                           charts drawn for the report and slides
```

The large intermediate files (embeddings, checkpoints, per-subject caches) stay on Google Drive and are
not part of the repository.
