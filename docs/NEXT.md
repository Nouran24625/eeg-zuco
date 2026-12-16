# NEXT: how to finish the runs (no Claude Code needed)

As of 2026-12-15, all remaining code is written, tested on synthetic data, and pushed to GitHub (`master`). What is left is to **run** it: one Mac script and one Colab session (CPU runtime only). This file lists every step, in order, with the expected times and what to check.

- **Notebook:** `eeg_project_final_v2.ipynb`.
- **Colab link (always opens the latest version from GitHub):**
  https://colab.research.google.com/github/Nouran24625/eeg-zuco/blob/master/eeg_project_final_v2.ipynb
- **Drive folders:** `MyDrive/eeg_project/data/processed_all/` (inputs), `MyDrive/eeg_project/results_all/` (results), `MyDrive/eeg_project/data/processed/cache/` (word caches).

**Rules that keep it safe:**
- **Never use "Run all."** Cell 4b would start the raw OSF downloads again. Run the cells by name, in the order below.
- **Every new cell is cached.** If Colab disconnects, open the link again, re-run the setup cells (step 0) and continue: finished pieces are skipped automatically.
- **Finding a cell by name:** in Colab, press Ctrl+F (Cmd+F on a Mac) and search for the text after `# ===`, for example `# === 15e.`. Or open the Table of contents (the list icon on the left).
- **Keeping the outputs:** a notebook opened from the GitHub link does not save its outputs. Right after opening it, choose **File → Save a copy in Drive**. Colab opens the copy in a new tab: work in that tab. Next time, open the copy from Drive (`MyDrive/Colab Notebooks/`) rather than the GitHub link, unless the code on GitHub has changed.
- **Runtime:** every Colab step in this file uses the **CPU** runtime. No step needs a GPU.
- **Do not change** `FORCE_*` flags, `SPLIT_MODE`, `SUBJECT_SET` or `RUN_FAST`. `RUN_FAST` only affects the already-trained C checkpoint (P4) and the cached P6 seeds; the new cells always use seeds 0, 1, 2.
- **Times** are estimates for the Colab CPU runtime (torch gets 1 thread there), scaled from Mac measurements by ×1.85. They assume about 10k trials in total and grow linearly with the real count, which 15a prints.

---

## Overview (order)

| # | Where | What | Time |
|---|---|---|---|
| A | Colab (CPU) | Let the running 15f finish; nothing to do if it has finished | — |
| B | Mac | Download 3 files from Drive → run `scripts/eegpt_embed_mac.py` → upload 9 files | ~30–45 min (incl. transfers) |
| C | Colab (CPU) | Setup → 15f re-check → GPU gate → 15a → 15c → 15d → 15e → 15g → 15h (ridge) → 18 → 15i | ~3–3.5 h (can be split over several sessions) |
| C+ | Colab (CPU), optional | 15h again with the MLP head → 15i | ~3 h more |
| D | (you) | Read `final_key_numbers_blocked.md`, the master table and the figures; write the report | — |

B and C can overlap: start C (up to 15d) while the Mac script runs, but run **15e only after the B files are uploaded**. Otherwise EEGPT is reported as `[pending]`; you can still add it later, see "Adding EEGPT later".

---

## A. The running 15f (Colab)
When it finishes, the last line is `[15f DONE] ...`. The data it saved are correct. The run from before the fix may have reported a "row_count_mismatch" for some subjects; this was a bug in the *check* only, and it is fixed on GitHub. Step C0 re-checks the saved files with the fixed check.

---

## B. EEGPT on the Mac (representation F)

### B1. Download from Google Drive (browser)
In `MyDrive/eeg_project/data/processed_all/`, download these **3 files** one by one (right-click → Download; downloading the whole folder would zip everything):
- `zuco1_sentences.npz`
- `zuco2_sentences.npz`
- `splits_blocked.json`

If the browser renames a file (for example `zuco1_sentences (1).npz` because an older copy is in Downloads), rename it back to the exact name above. Put the 3 files in one folder, `~/eeg_data/processed_all/`:

```bash
mkdir -p ~/eeg_data/processed_all
```

```bash
mv ~/Downloads/zuco1_sentences.npz ~/Downloads/zuco2_sentences.npz ~/Downloads/splits_blocked.json ~/eeg_data/processed_all/
```

### B2. Get the code and a Python environment (one time, ~5–10 min)
Update the repository (it is already at `~/Projects/eeg-zuco` on this Mac):

```bash
cd ~/Projects/eeg-zuco && git pull
```

(Only if the folder does not exist: `git clone https://github.com/Nouran24625/eeg-zuco.git ~/Projects/eeg-zuco`.)

Create the environment with Anaconda's Python (3.13). The macOS `python3` can be too old (3.9) for braindecode 1.8.1:

```bash
/opt/anaconda3/bin/python3 -m venv ~/eegpt-venv
```

```bash
~/eegpt-venv/bin/pip install "braindecode[hub]==1.8.1" torch scipy mne safetensors huggingface_hub
```

Check the installed versions. This should print `braindecode 1.8.1` and a torch version:

```bash
~/eegpt-venv/bin/python -c "import braindecode, torch; print('braindecode', braindecode.__version__, '| torch', torch.__version__, '| mps', torch.backends.mps.is_available())"
```

### B3. Run (~15–25 min on an M3 with the Apple GPU (MPS); the EEGPT weights, ~100 MB, download on the first run)

```bash
~/eegpt-venv/bin/python ~/Projects/eeg-zuco/scripts/eegpt_embed_mac.py --data ~/eeg_data/processed_all --out ~/eeg_data/eegpt_upload
```

**What to check in the output:**
- The first line says `EEGPT: 102 of 103 checkpoint tensors loaded (skipped ['chans_id'])` and lists `chans_id [0, 2, 7, 9, 11, 13, 15, 25, 27, 29, 31, 33, 43, 45, 47, 49, 51, 59, 61]`. Any other message means the weights did not load: stop there.
- `[zuco1] N trials ...` and `[zuco2] N trials ...`: N must match what cell 15a prints for each dataset.
- Progress lines with the minutes left, then 4 `[saved]` lines per dataset, then `[DONE]`.
- If it stops (sleep, Ctrl-C), run the same command again. Finished files are skipped.
- If MPS raises an error, add `--device cpu`. It is about 4× slower (~1–1.5 h) but gives the same numbers.

### B4. Upload to Google Drive (browser)
Upload **all 9 files** in `~/eeg_data/eegpt_upload/` to `MyDrive/eeg_project/results_all/` (not to a subfolder):
- `emb_F_zuco1.npz`, `emb_F_zuco2.npz`
- `emb_F_ea_zuco1.npz`, `emb_F_ea_zuco2.npz`
- `emb_noise_F_zuco1_blocked.npz`, `emb_noise_F_zuco2_blocked.npz`
- `emb_noise_F_ea_zuco1_blocked.npz`, `emb_noise_F_ea_zuco2_blocked.npz`
- `eegpt_manifest.json`

Wait until Drive shows that the upload has finished before running cell 15e. If 15e still says `[pending]` for F although the files are in `results_all/`, Colab's view of Drive is lagging: wait 1–2 minutes and run 15e again.

---

## C. Colab session (CPU runtime)

Open the Colab link. Check that the runtime is **CPU**: Runtime → Change runtime type → CPU. Run the cells **by name, top to bottom, one at a time**. Each cell starts with a comment line `# === <name>`.

### C0. Setup (~3–5 min)

| Cell | Check in its output |
|---|---|
| `# === 1. Mount Google Drive` | Accept the Drive permission; it prints the mount |
| `# === 2. Global Configuration Cell` | `[Config Initialized] ... DEVICE=cpu` |
| `# === 2b. Subject set` | `SUBJECT_SET = all`, results → `.../results_all` |
| `# === 3. Install Dependencies in Colab` | Ends without an error. If Colab asks to restart the session, restart it, then run 1, 2 and 2b again (not 3) |
| `# === 15f. Word-level cache v2` | `to do: 0`, then `[15f DONE] ... not matching: none | ... all-NaN rows in 4b (no data, ignored): N`. This re-checks every saved file. If a subject is still listed as not matching, note it and continue: 15g does not depend on this check |

Skip cells 4b, 5, 5b, 6, 8–12b: their outputs are already on Drive.

### C1. Shared cells (~15–20 min)

| Cell | Time | Check in its output |
|---|---|---|
| `# === GPU gate` | s | `No GPU: continuing on cpu ...` (it does not stop) |
| `# === 15a. Shared utilities` | ~12–15 min | `[UTILITIES READY]`. Note the trial count per dataset (zuco1, zuco2), which should match the Mac script's N. Shapes: A (N, 525), B and C (N, 3800). `SPLIT_MODE = blocked` |
| `# === 15c. Improvements` | s | `[CACHE HIT] p5c_improvements_blocked.csv`, a table and a figure. Needed because it defines the helpers that 15h uses |
| `# === 15d. Representation D` | s | `[CACHE HIT] p5d_wordlevel_blocked.csv`. Needed because it defines `build_word_features` |

Skip cell `15. Phase P5` (its results are cached and 15i reads the CSV), and skip P3/P4 (cells 13, 14).

### C2. 15e: LaBraM, EA variants, EEGPT check (~25–35 min on the first run, then seconds)
Run `# === 15e.` and check:
- `[saved] emb_E_zuco1.npz (N, 3800)` and similar lines: 8 files per dataset (E, E_ea, A_ea, B_ea, each clean and noise).
- The status table at the end:
  - With the Mac files uploaded: all 6 representations per dataset are `ready`.
  - Without them: `F` and `F_ea` show `[pending] upload ...`.
- The last lines print each representation's shape and mean/sd. A NaN, or an sd of exactly 0, means something is wrong.
- `RuntimeError: ... trial order differs`: the uploaded F files come from a different `processed_all`. Re-download the 3 files (B1), re-run the Mac script with `--force` and re-upload.

### C3. 15g: linear probes (~45–70 min on the first run). Run 15e first in the same session, otherwise E, F and the EA variants are left out

(Since 2026-12-16 the class probes correct for class imbalance. The result files are named `p5g_*_v2_*`, and older pieces are ignored, so 15g recomputes everything once: ~25–30 min.)
Run `# === 15g.`.

**Progress lines:**
- One line per representation: `[zuco1] A: 40 rows (x min, total y min)`.
- The first time, it also prints `[cached] emb_noise_B_zuco1_blocked.npz`, and the same for C (the noise passes through CBraMod, ~11 min in total).
- The word level prints `zuco1: N words | not fixated … | fixated without band power … | kept … | missing channel values imputed: x%`, then `zuco1: N fixated words | train … | val … | test …`. If more than a few % of the channel values are imputed, mention it in the report. Check that test > 0, and that `zipf==0 (unknown)` is small (a few %).

**What to check in the final table** (`p5g_summary_blocked.csv`):
- **subject ID, baseline:** EEG is far above chance for A, B and C (expected, and a nuisance). With *subject-normalized* it falls to chance, or even 0 (this is expected and is explained in the cell's markdown).
- **Controls:** every `Control: noise input` and `Control: shuffled labels` row should be near chance, with p_perm mostly > 0.05. If a noise-input row is far above chance, report it: it means the pipeline leaks.
- **sentence length:** compare EEG with `Control: length-only`.
- **Word level:** compare `EEG` against `Control: fixation measures only` and `EEG + fixation measures`.

### C4. 15h: heads, paired tests, leave-subjects-out CV (pass 1, ridge only: ~1–1.5 h)
These times are scaled from a synthetic run on the Mac at realistic sizes: ZuCo 1 took ~19 min on one thread, almost all of it in the MLP fits. Leave `RUN_MLP_15H = False` (the default) for this pass.
If the session may not last that long, run it anyway: each finished representation is saved, so after a disconnect you only redo the setup (C0 without 15f, then C1), run 15e, 15g and 15h again (finished pieces load in seconds), and 15h continues where it stopped.
Run `# === 15h.`.

**Progress lines:**
- `p5h_zuco1_A_blocked.csv: N rows (x min)` for each representation, and `p5h_zuco1_controls_blocked.csv`.
- Then `p5h_loso_zuco1_A_blocked.csv ...` (the CV; no EA variants), and `[zuco1] done (x min)`.

**What to check:**
- **(Pass 2 only) The MLP (CLIP) + cosine rows should reproduce P5/15c.** For A, B and C, the single-trial MRR and 2-vs-2 should be close to the P5/15c values. They are not bit-identical, because the original ran on a GPU and this runs on a CPU.
- **Paired test:** `delta_mrr` > 0 with a small `q_bh` is the only evidence that EEG carries sentence information beyond the noise control.
- **LOSO table:** `n_folds = 5`. The pooled paired test has about 5× more queries than the fixed split.

If even pass 1 is too slow, set `RUN_LOSO = False` at the top of the cell and run it again. Finished pieces are kept.

**Optional pass 2 (C+, ~3 h, any later session):** set `RUN_MLP_15H = True` at the top of 15h. Run C0 (without 15f), C1 and 15e, then 15g (cached, seconds), then 15h, then 15i. This adds the MLP (CLIP) rows, which reproduce P5/15c, and their paired tests. The pass is cached per representation, so a disconnect only loses the representation in progress: repeat the same sequence. Afterwards, 15i reports the heads of the most recent 15h run. To return to the ridge-only tables, set `RUN_MLP_15H = False` and run 15h (seconds, cached) and 15i again.

### C5. Final tables (~2 min)

| Cell | Check |
|---|---|
| `# === 18. Phase P8: final tables & figure` | Tables 1–7 (old cells; reads CSVs only). If it raises an error, skip it: 15i does not need it |
| `# === 15i. Final master table` | Master table printed; `[SAVED] master_table_blocked.csv / .xlsx`; 3–4 figures; the "Key numbers" block. Any `[pending run] <cell>` line names a cell that has not produced its CSV yet |

The discussion markdown under 15i is qualitative. **Every number for the report comes from the Key numbers block** (`results_all/final_key_numbers_blocked.md`) or from the master table. Do not copy numbers from memory.

Optionally also run `# === 16.`, `16b`, `17`, `17b`, `17c`, `17d` and `18b`. They print `[CACHE HIT]` and redraw their figures from the saved CSVs, but they also need 15a in the same session.

---

## Adding EEGPT later
If 15e ran before the F files were uploaded:
1. Upload the files (B4).
2. Run C0 (setup, without 15f) and C1.
3. Run 15e again (seconds: the files are checked and registered).
4. Run 15g and 15h again. Only the F and F_ea pieces are computed, ~15–25 min.
5. Run 15i.

## Output files (all in `MyDrive/eeg_project/results_all/`)
- `master_table_blocked.csv` / `.xlsx`: the master table, plus sheets for the probes, the LOSO results and the paired tests.
- `final_key_numbers_blocked.md`: the generated key numbers.
- `p5g_probes_blocked.csv` and `p5g_summary_blocked.csv` (15g); `probes/` holds the per-piece cache.
- 15h: `p5h_heads_blocked.csv`, `p5h_summary_blocked.csv`, `p5h_paired_blocked.csv`, `p5h_loso*_blocked.csv`; `heads/` holds the per-piece cache.
- `emb_E*.npz`, `emb_F*.npz`, `emb_A_ea*`, `emb_B_ea*`, `emb_noise_*` (15e and the Mac script).
- `figures/p8_forest_heads_blocked.png`, `figures/p8_probe_heatmap_*_blocked.png`, `figures/p8_ea_effect_blocked.png`.

## Troubleshooting
- **`NameError: ... run cells 15a, 15c, 15d and 15g first`:** a prerequisite cell was not run in this session. Run it (it is cached) and re-run the failing cell.
- **`FileNotFoundError: ..._words_v2.npz missing: run cell 15f first`:** 15f has not finished for that subject. Run 15f; it resumes.
- **Out of memory / "session crashed":** reconnect, then run C0 (without 15f), C1 and 15e again, then continue from the cell that crashed. Results finished before the crash are kept.
- **Colab disconnects during a long cell:** the same procedure: C0 without 15f, C1, then 15e, 15g and 15h in that order (all cached), up to the cell that was interrupted. 15e, 15g and 15h save one file per representation, so at most one representation is lost.
- **`wordfreq` install fails in 15g:** run `!pip install wordfreq` in a new cell, then re-run 15g.
- **To recompute something on purpose:** set that cell's `FORCE_*` flag to `True`, run it, then set the flag back to `False`.

## Not done (documented limitations)
- **C retrain** (SSL on train subjects × train sentences only) was optional and has not been written. The report shows C as "C (v1, SSL saw test-sentence EEG)" and lists the leak as a limitation. This happens automatically through `C_IS_V1 = True` in 15i.
- **E and F under the P6 degradations:** skipped, as decided.
