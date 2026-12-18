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