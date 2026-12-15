# PLAN: next steps for `eeg_project_final_v2-2.ipynb`

Status: **approved 2026-12-15, revised the same day for CPU-only Colab** (§5 supersedes the GPU estimates in §4).
Done: part 1, cell 5b (verification snippet), with braindecode pinned to 1.8.1 (commit 3bcca82). Its output has not been received yet.
Sources read: `CLAUDE.md`, `docs/EEG project description.pdf`, and the sources of all 39 notebook cells (outputs were not loaded).
Hugging Face model cards and configs, braindecode docs and PyPI were read on 2026-12-15.

---

## 1. Where the project stands

### 1.1 Pipeline (cell order)

| Cells | What they do |
|---|---|
| 1–3 | Mount Drive. Config: `RUN_FAST=True`, 200 Hz, `W_SEC=2.0`. `SUBJECT_SET="all"` sends outputs to `processed_all/` and `results_all/`. |
| 4, 4b | `pip install braindecode[hub] ...` (**no version pin**). Finds every NR file on OSF and downloads them one at a time. Writes the sentence cache `cache/{ds}_{sub}.npz` (content, rawData, omissionRate) and the word cache `cache/{ds}_{sub}_words.npz`, then deletes the raw file. |
| 5–P1 | Checks CBraMod (`braindecode/cbramod-pretrained`, `return_encoder_output=True`). Inspects both .mat formats. |
| P2 (8–12b) | Channel check: correlation falls with 3-D distance. Maps 19 HydroCel electrodes to 10-20 positions (`CH_19_INDICES`). Picks the window (W=2 s; keeps trials with omission < 0.90 and at least 2 s). Preprocessing: NaN interpolation, 0.5–45 Hz IIR band-pass, 50 Hz notch, 500→200 Hz, first 2 s, per-trial robust z-score (median/IQR), clip at ±15, float16. Six quality metrics are saved per trial. Splits: fixed subjects (val ZMG/YDR, test ZPH, ZKH/YRH; all other subjects train) with a random 80/20 sentence split (`splits.json`). The **blocked** split (`splits_blocked.json`) holds out 5 contiguous test blocks with ±5-sentence buffers. |
| GPU gate | Pass 1 (CPU) stops here. |
| P3 | A = log band-power (5 bands × 105 ch = 525). B = frozen CBraMod on X_19 (output (B,19,2,200) → mean over patches → 3800). |
| P4 | C = CBraMod fine-tuned with masked-patch reconstruction (50% of 1-s patches masked; 8 epochs when RUN_FAST) on train-subject trials from both datasets. |
| 15a | Shared utilities: `DATA`, `SPLITS` (`SPLIT_MODE="blocked"`), `REPS`, `trial_mask`, MiniLM-L6 sentence vectors (`text_matrix`), `fit_head` (MLP 256→384, CLIP loss with same-sentence masking, 30 epochs, seeds 0,1,2), retrieval metrics (top-1/5/10, MRR, chance, label-permutation p), degradations, quality features. |
| P5 (15) | Retrieval: train subjects × train sentences → **unseen subjects × unseen test sentences**. The candidates are all test sentences. Controls: noise input (Gaussian EEG passed through the same pipeline), shuffled pairs, length-only. |
| 15c | Per-subject normalisation (label-free), averaging over unseen readers (test + val subjects), 2-vs-2 accuracy. |
| 15d | D = word-level fixation EEG (ZuCo TRT band power, 8 bands × 105 = 840, log, mean of the first 8 fixated words). |
| P6, 16b | Robustness. Natural quality vs rank. Noise at 20…−5 dB and 10–50% channel dropout. Standard / augmented / quality-aware heads. A subject-ID probe with cosine stability. |
| P7, 17b–17d | Seen vs unseen subjects. Cross-dataset transfer. Trial-position control. Cross-dataset controls. Random vs blocked split. |
| P8, 18b | Tables 1–7 and `final_tables*.xlsx`. Main figure. An example trial. |

### 1.2 Evaluation protocol (headline)
- **Blocked sentence split × held-out subjects.** The head only ever sees train subjects × train sentences. Buffer sentences are excluded.
- The same seeds (0,1,2), the same candidate set (all test sentences of the dataset) and the same head are used for every condition.
- Controls: noise input, shuffled pairs, length-only, trial-position.
- Metrics: top-k, MRR and 2-vs-2, with chance levels and a label-permutation p (1000 / 500 permutations).
- **Not yet in the notebook:** Benjamini–Hochberg FDR, and any direct test of EEG against the noise control (the current p-values only test against chance).

### 1.3 Results (qualitative; I did not open the outputs, as CLAUDE.md asks)
- **Sentence retrieval on unseen subjects is at chance and does not beat the controls** (your summary). This holds for A, B, C and D, in both datasets, in the single-trial setting and when averaged over readers.
- From the code comments:
  - Subject identity dominates every representation (the subject-ID probe scores 88–99%).
  - The seen-subject and cross-dataset band-power effects were followed up with a trial-position (session-order) control. Sentence order is almost identical for every subject (ρ ≈ 0.99–1.00). That is why the blocked split became the headline.
- The final numbers in the report must be regenerated from the CSVs in `results_all/`. **`RUN_FAST` is still True**, so final results need a RUN_FAST=False run (see §5).

### 1.4 Issues found while reading (no change made; each needs your decision)
1. **The braindecode version is not pinned.** `pip install braindecode[hub]` now installs **2.1.0** (released 2026-11-23), not 1.8.x. According to the whats_new page, 2.0.0 brought breaking changes: BENDR checkpoints "load but predict differently", LaBraM CLS-readout changes, pickle breakage, and `return_features=True` as the common API. The CBraMod argument `return_encoder_output=True` may now behave differently. The cached B/C embeddings were made with an unknown version. **Proposal:** print `braindecode.__version__` in cell 5, then pin it (`braindecode[hub]==X.Y.Z`) so that A/B/C and the new models are all computed with one version. I could not confirm that 1.8.x exists: PyPI showed a bot challenge, and two summaries of the release history disagreed. The snippet in §2.3 settles this.
2. **The SSL stage saw EEG of test sentences.** P4 trains on *all* trials of train subjects. With the blocked split, that includes train subjects reading the **test sentences** (EEG only, no text). Test subjects are never used, but the rule "test sentences never touch training" is strictly broken. **Proposal:** retrain C on train subjects × train sentences only (8–15 epochs, about 10–20 min on a T4, estimated), or keep C and state this as a documented limitation. Your call.
3. **Only 3 unseen test subjects** (2 in ZuCo 1, 1 in ZuCo 2), against about 24 train subjects. The ridge head in 15h is cheap enough to add an optional **leave-subjects-out cross-validation** over subjects (blocked sentence split kept fixed). It would be reported next to the fixed split, not instead of it.
4. **Input scale for foundation models.** X_19 is a robust z-score (IQR units). CBraMod and LaBraM were pretrained on µV/100-scaled signals; their cards do not state the scale. The new cell will use exactly the same input for every model. Input scale goes on the limitations list, not into a sweep (a sweep would cost GPU time).

---

## 2. Pretrained EEG foundation models in the HF `braindecode` org

These values were read from each repo's `config.json` and `README.md`. "n/s" = not stated in the card.

| Repo | Class | Channels | sfreq | Pretrain window | Patch | Size / notes | Fit for ZuCo 2 s × 19 ch @ 200 Hz |
|---|---|---|---|---|---|---|---|
| `cbramod-pretrained` (in use) | CBraMod | 19 (README) | 200 Hz (README) | 30 s | n/s (1 s in practice: our output has 2 patches × 200) | TUEG | in use |
| `labram-pretrained` | Labram | 128-name vocabulary in `chs_info` (FP1…O2, T3–T6, 10-10 names, some bipolar pairs) | n/s | `n_times` 3000 | n/s | many corpora (TUH, SEED, …) | **good**: our 19 10-20 names are in the vocabulary. sfreq and patch need verifying. |
| `eegpt-pretrained` | EEGPT | 62 (10-10 names, listed) | **256 Hz** | 4 s = 1024 | 64 samples (250 ms) | README: "does not resample". Channel projection onto 19 10-20 channels. | **good**: resample 2 s to 256 Hz = 512 samples (8 patches). Shorter-than-pretraining input needs verifying. |
| `biot-pretrained-prest-16chs` / `-six-datasets-18chs` | BIOT | 16 / 18 **bipolar** (names n/s) | 200 Hz | `n_times` 1000 (5 s) | n/s | PREST resting EEG / supervised multitask | possible: we can build the 16-channel double-banana from our 19 10-20 channels, but the order must be verified |
| `codebrain-pretrained` | CodeBrain | 19 (listed: C3…T6) | 200 Hz | 30 s (6000) | 200 | TUEG, encoder only | **drop-in** (same setup as CBraMod, so less diverse) |
| `eegdino-small-pretrained` | EEGDINO | 19 10-20 (names n/s) | 200 Hz (README table) | 1000 | 200 | braindecode ≥ 1.5. README notes some pretraining data is CC-BY-NC. | drop-in |
| `STEEGFormer-base` | STEEGFormer | 145-slot montage vocabulary | n/s (pretraining preprocessed at 128 Hz) | 1000 | 16 | 768-d, 12 layers | possible: resample to 128 Hz |
| `SignalJEPA-pretrained` | SignalJEPA | 19 | 128 Hz | config 2 s / README 16 s | n/s | **deprecated**. Use `signal-jepa` / `signal-jepa_without-chans`. | not recommended |
| `braindecode-bendr` | BENDR | 20 | 250 Hz | 1000 | conv | 512-d. 2.0 says checkpoints "predict differently". | not recommended |

**Embedding shapes are not stated in any card.** They have to be measured with the snippet below.

### 2.1 Recommendation for 15e
- **E = LaBraM** and **F = EEGPT**. They differ from CBraMod in architecture, tokenisation and pretraining corpora, and both are widely cited.
- **Fallback:** CodeBrain or EEGDINO if a shape or channel check fails (both are drop-ins at 19 ch, 200 Hz, 1-s patches).

### 2.2 Euclidean Alignment (EA) option
For each subject: R_s = the mean over that subject's trials of the 19×19 spatial covariance. Then X̃ = R_s^{-1/2} X. EA needs no labels and uses only the subject's own trials, so test subjects are aligned with their own label-free statistics, which the rules allow. It is applied to X_19 before every encoder (A on 105 ch with its own R_s), as an `_ea` variant of every representation.

### 2.3 Colab verification snippet (now cell 5b; CPU runtime, a few minutes)
```python
import braindecode, torch, numpy as np, mne, importlib
print("braindecode", braindecode.__version__)
STD19 = ["Fp1","Fp2","F7","F3","Fz","F4","F8","T7","C3","Cz","C4","T8","P7","P3","Pz","P4","P8","O1","O2"]
info = mne.create_info(STD19, 200.0, "eeg"); info.set_montage("standard_1020")
chs19 = info["chs"]
CANDS = [("CBraMod","braindecode/cbramod-pretrained",{}),
         ("Labram","braindecode/labram-pretrained",dict(n_chans=19, chs_info=chs19, n_times=400)),
         ("EEGPT","braindecode/eegpt-pretrained",dict(n_chans=19, chs_info=chs19, n_times=512)),
         ("BIOT","braindecode/biot-pretrained-prest-16chs",{}),
         ("CodeBrain","braindecode/codebrain-pretrained",{}),
         ("EEGDINO","braindecode/eegdino-small-pretrained",{})]
def shape(o):
    if isinstance(o, dict): return {k: shape(v) for k, v in o.items()}
    if isinstance(o, (tuple, list)): return [shape(v) for v in o]
    return tuple(o.shape) if hasattr(o, "shape") else type(o).__name__
for cls_name, repo, kw in CANDS:
    print("\n==", cls_name, repo)
    try:
        cls = getattr(importlib.import_module("braindecode.models"), cls_name)
        m = cls.from_pretrained(repo, **kw).eval()
        print("  n_chans", getattr(m, "n_chans", None), "| n_times", getattr(m, "n_times", None),
              "| sfreq", getattr(m, "sfreq", None), "| params %.1fM" % (sum(p.numel() for p in m.parameters()) / 1e6))
        C, T = m.n_chans, m.n_times
        for k in [{}, {"return_features": True}]:
            try:
                with torch.no_grad(): print("  forward", k, "->", shape(m(torch.randn(2, C, T), **k)))
            except Exception as e: print("  forward", k, "FAILED:", repr(e)[:200])
    except Exception as e:
        print("  LOAD FAILED:", repr(e)[:300])

# Word cache contents (§3)
z = np.load(CACHE_DIR / "zuco1_ZJS_words.npz", allow_pickle=True)
print(z.files, "| sentences", len(z["content"]), "| words[0]", z["words"][0].shape, z["words"][0].dtype)
```
Paste the output back to me. 15e will then use the measured shapes and the exact `from_pretrained` arguments that worked.

---

## 3. What the word-level cache contains

Based on cell 4b (which writes it) and 15d (which reads it):
- `content`: an object array with **one sentence string per sentence**.
- `words`: an object array with, per sentence, a float32 matrix of shape **(n_fixated_words, 840)** = TRT band power for 8 bands (t1,t2,a1,a2,b1,b2,g1,g2) × 105 channels.

It contains **no word text, no word position in the sentence, no fixation count and no FFD/GD/TRT durations**. Words without all 8 TRT vectors (that is, unfixated words) are dropped silently. Because of that, the rows **cannot be matched back to `content.split()`**: you cannot tell which word each row belongs to.

**Consequence:** the word-level probes (content vs function word, length, frequency) need a re-extraction. **15f** (CPU only) would re-download each NR file once and write `cache/{ds}_{sub}_words_v2.npz` with, per word: `word` text, index in the sentence, `nFixations`, `TRT`/`FFD`/`GD` durations, and the 840 TRT band-power features (NaN when not fixated). The old cache is left untouched. The snippet above confirms the keys on Drive.

---

## 4. Plan of new cells

Each new code cell gets a markdown explanation cell before it, in the existing style. Each cell caches its result to `results_all/*_blocked.csv` (or `emb_*.npz`) and skips the work when the file exists (`FORCE_*` flags). Edits go to the .ipynb as JSON, the existing cells and outputs are left as they are, and nbformat validates the file. They are inserted after 15d unless stated otherwise.

### (a) 15e: two more frozen foundation models + EA (forward passes only, device-agnostic)
- **E = LaBraM** and **F = EEGPT** (input resampled to 256 Hz), both frozen. Embedding = the mean of encoder tokens over time (and channels if needed), as with B.
- An **EA variant** of A, B, E and F (`A_ea`, `B_ea`, …). C uses the existing checkpoint (or the retrained one, see §1.4-2).
- Forward passes per dataset: clean X, and the **same noise-input X** as P5 (seed 123, train-subject channel statistics), so the noise control passes through each encoder. Cached to `emb_{E,F}{_ea}_{ds}.npz` and `emb_noise_*`.
- **Evaluation:** the same P5/15c protocol (MLP head, seeds 0–2, same candidates) with every control: noise input, shuffled pairs, length-only, trial-position. Baseline and subject-normalised pipelines; single-trial and averaged-over-readers settings. The head is a small MLP and runs on CPU, so this part uses no GPU. Writes `p5e_foundation{RES_TAG}.csv`.
- *Optional, needs approval:* E and F under the P6 degradations (noise and dropout). That adds 8 more forward passes of the test set per model.
- **Colab time (estimated):**
  - GPU: about 15–25 min (2 models × {clean, noise} × {raw, EA} forward passes, plus model downloads).
  - CPU evaluation: about 45–60 min.
  - If §1.4-2 is approved, retraining C adds about 10–20 min of GPU.

### (f) 15f: re-extract word-level text (CPU, data pass)
- As described in §3. This is the only route to word-level content and function word, length and frequency labels.
- Frequency comes from `wordfreq` (Zipf). Function words come from a fixed closed-class list (determiners, prepositions, pronouns, conjunctions, auxiliaries), written in the cell so it can be checked.
- **Placement:** the cell must run in the CPU pass, so it has to come before the GPU gate, even though it is numbered 15f. *Decision for you.*
- **Colab time:** about 1.5–2 h CPU (the same downloads as 4b), and about 0.5–1 GB of extra Drive space (estimated).

### (b) 15g: linear probe tasks on all representations (CPU)
- Representations: A, B, C, D, E, F, and their `_ea` / subject-normalised variants.
- Probe: `StandardScaler + LogisticRegression` or `RidgeCV`. Regularisation is chosen on **val subjects** only. Trained on train subjects × train sentences; tested on **unseen subjects × test sentences** (blocked).
- Tasks:
  - **Subject ID** (a nuisance; lower is better for transfer). Train-subject trials, train → test sentences, as in 16b.
  - **Session position** (a nuisance): regression R² and a 5-bin classification.
  - **Sentence length** (number of words), from the sentence-level 2 s window.
  - **Word level (D only, needs 15f):** content vs function word, word length, Zipf frequency, per fixated word. Fixation duration (TRT) and nFixations are also fitted as a covariate-only baseline, so a probe has to beat "duration explains it".
- Controls for every probe: noise-input features through the same pipeline, shuffled training labels (seeds 0–2), and length-only and trial-position features as baseline probes.
- Metrics: balanced accuracy or R², chance or majority level, a label-permutation p on the fixed predictions (1000 permutations), and BH-FDR across all probe tests.
- Writes `p5g_probes{RES_TAG}.csv`.
- **Colab time (estimated):** about 20–40 min CPU; the word-level part depends on the number of fixated words.
- Note: A/B/C/E/F are 2-s sentence windows with no fixation timing, so word-level probes are possible only for D. This is a stated limitation.

### (c) 15h: ridge + CSLS heads only (CPU)
- **Ridge:** a closed-form map EEG features → MiniLM vectors, with α chosen on val subjects × train sentences. **CSLS retrieval:** cross-domain similarity local scaling, k=10, to reduce hubness. The query-side term uses the other unlabeled test queries, which is label-free; this is stated in the cell.
- Applied to every representation (A–F, ±EA, ±subject normalisation), with every control, the same seeds (they matter for the noise and shuffle controls) and the same candidates. Single-trial and averaged-over-readers settings. Top-1/5, MRR, 2-vs-2, permutation p.
- **New:** a paired sign-flip permutation test of **EEG against the noise-input control** on per-query reciprocal ranks, plus BH-FDR.
- *Optional, needs approval:* leave-subjects-out CV (§1.4-3).
- Writes `p5h_ridge_csls{RES_TAG}.csv`.
- **Colab time (estimated):** about 15–30 min CPU, plus about 20 min if the CV is approved.

### (d) 15i + P8 rewrite: master table, figures, discussion (CPU)
- **Master table** `master_table_blocked.csv` / `.xlsx`, built only from the saved CSVs: representation × head (MLP / ridge-CSLS) × pipeline × setting.
  - Columns: mean ± std over seeds, chance, Δ against the noise control, the permutation p, and BH-FDR q (one family across all EEG-vs-chance and EEG-vs-noise tests).
  - Probe results go in a second sheet.
- **Figures:**
  1. A forest plot of MRR and 2-vs-2 for each representation and head, with the controls and chance.
  2. A probe heatmap (representation × task, score relative to chance).
  3. EA vs no-EA (subject-ID accuracy against unseen-subject retrieval).
- **Discussion:** rewritten as a markdown cell with qualitative text only. Every number in it is printed by code from the CSVs (a generated "key numbers" block), so nothing is typed by hand.
- **Colab time (estimated):** about 5 min CPU.

---

## 5. Decisions (approved) and run order for a CPU-only Colab

### 5.1 Decisions
1. braindecode is pinned to **1.8.1**. If LaBraM or EEGPT does not load under it (cell 5b), I report that before switching versions or models.
2. **C retrain** on train subjects × train sentences only. **Now optional and last.** If it runs, C and everything cached from C are recomputed (FORCE), and the old C stays in the report as one row labelled "C (v1, SSL saw test-sentence EEG)". If it is skipped, the report shows C v1 and lists the leak as a limitation.
3. 15f goes before the GPU gate.
4. A paired test of EEG against the noise control, and BH-FDR across the family.
5. Leave-subjects-out CV (5 folds over subjects) for the **headline retrieval only**, with ridge heads on cached embeddings. It is skipped if it would take more than about 1 h of CPU (the cell measures this and prints an ETA first).
6. No E/F under degradations.
7. Notebook renamed to `eeg_project_final_v2.ipynb` (done, ed5f32f).

### 5.2 Device rules for all new cells
- Every new cell uses `DEVICE` from cell 2 (cuda, then mps, then cpu). Nothing assumes CUDA.
- Every forward-pass loop times its first batches, prints an ETA, and **stops with a message if the ETA is over 60 min**, unless `ALLOW_LONG_CPU = True`. Nothing silently runs for hours.
- The **GPU gate** cell becomes a switch: `ALLOW_CPU_AFTER_GATE = True` lets Run all continue on a CPU runtime. Cells after the gate are already cached (P3, P4, P5, 15c, 15d, P6, 16b, P7, 17c, 17d), so they only read CSVs.
  - Exceptions: **15a** recomputes B and C in memory (two CBraMod forward passes over all trials), and **17b** has no cache, so it refits its MLP heads.

### 5.3 CPU cost estimates (2-core Colab CPU; *estimates*, not measured)
Assumptions:
- About **8–10k trials** in total: ZuCo 1 has about 300 NR sentences × 12 subjects and ZuCo 2 about 350 × 18, minus the trials filtered out. The real count is printed by cell 15a, which I have not read.
- About 20–50 GFLOP/s effective throughput on 2 cores.

| Model | Tokens per trial | Params | One pass over all trials (2-core CPU) |
|---|---|---|---|
| CBraMod (B, C) | 19 ch × 2 patches = 38 | ~5M | ~2–5 min |
| LaBraM (E) | 19 × 2 = 38 | ~6M (base, from the paper; cell 5b prints the real value) | ~2–6 min |
| EEGPT (F) | 19 × 8 patches = 152 (512 samples @ 256 Hz, 64-sample patches) | **unknown until 5b prints `params_M`**: ~25M would give ~15–30 min per pass; ~100M would give ~1–2 h per pass | **at risk** |

15e needs **4 passes per model**: clean and noise-input, each with and without EA. If EEGPT is about 25M parameters, F alone takes about 1–2 h on the Colab CPU. That is over the 1 h limit, so **I flag it now, as you asked.** Options, decided once 5b prints the parameter count:
- (i) Run F on your Mac (M3, MPS or 8 CPU cores): a standalone script reads only `data/processed_all/` and writes `emb_F*.npz`, which you upload to `results_all/`.
- (ii) Run only 2 passes on Colab (clean and noise-input, raw only), with EA for EEGPT left out.
- (iii) Replace EEGPT with CodeBrain or EEGDINO (19 ch at 200 Hz like CBraMod; cheap, but less diverse).

My recommendation is (i). LaBraM stays on Colab.

### 5.3b Measured (2026-12-15): loading recipes and timings
Tested on random input. Colab runs used cell 5b; Mac runs used a venv with braindecode 1.8.1 and torch 2.13 (CPU / MPS). **Colab's CPU runtime gives torch only 1 thread.**

**Loading recipes that work under 1.8.1** (15e will use exactly these):
- **CBraMod (B/C):** `from_pretrained(..., return_encoder_output=True)` → (B, 19, 2, 200). All 211 checkpoint tensors loaded. Unchanged.
- **LaBraM (E):**
  1. Load with its own config: `Labram.from_pretrained(repo, n_outputs=1)`. All 221 of 221 tensors load.
  2. Set `patch_embed[0].n_patchs = 2`.
  3. Keep only the first 3 rows of `temporal_embedding` (CLS + 2 one-second patches). This is the same first-n slicing as the original LaBraM; in 1.8.1 the model reads the patch count from its build-time n_times instead.
  4. Forward with `m(x, ch_names=STD19, return_features=True)` → `features` (B, 38 = 19 ch × 2 patches, 200) and `cls_token` (B, 200).

  Embedding = mean over the 2 patches per channel, flattened → 3800, the same pooling as B. The output is deterministic and depends on the input.
- **EEGPT (F):**
  1. Build `EEGPT(n_outputs=1, n_chans=19, chs_info=<our 19 10-20 names>, n_times=512, sfreq=256, chan_proj_type="none")`.
  2. Load the checkpoint with `strict=False`, skipping only `chans_id`. 102 of 102 encoder tensors load identically; `chans_id` is rebuilt for our 19 names as [0, 2, 7, 9, 11, 13, 15, 25, 27, 29, 31, 33, 43, 45, 47, 49, 51, 59, 61], all among the 62 pretrained channel IDs. Only the unused probe head is random.

  This works because the encoder attends across channels within each time patch and has no time position embedding, so the 2 s input (512 samples at 256 Hz, 15 patches of 64 with stride 32) needs no new weights. Input: 2 s resampled 200 → 256 Hz. Output `features` (B, 15, 4 × 512 = 2048); embedding = mean over patches → 2048.
  - In 1.8.1, `from_pretrained` with the default `chan_proj_type` fails (19 vs 62 `chans_id`).
  - With `chan_proj_type="none"` it loads, but only at 62 ch × 1024.

**Timings (ms per trial):**

| Model | Colab CPU (1 thread, measured) | Mac CPU 1 thread | Mac CPU 8 threads | Mac MPS |
|---|---|---|---|---|
| CBraMod 19×400 | **34.1** | 18.5 | 16.0 | — |
| LaBraM 19×400 | ≈15 (scaled) | 8.2 | 7.4 | — |
| EEGPT 19×512 | ≈320 (scaled) | 174 | 99.5 | **23.5** (matches CPU within 1e-5) |
| EEGPT 62×1024 (native) | 2753 (measured) | — | — | — |

The Colab/Mac 1-thread factor is 34.1 / 18.5 ≈ 1.85, measured on CBraMod.

**15e cost** for 4 passes (clean and noise input, each with and without EA), assuming about 10k trials (the real count is printed by 15a; time scales linearly with it):
- **LaBraM on Colab CPU:** ≈ 15 ms × 10k × 4 ≈ **10 min**.
- **EEGPT on Colab CPU:** ≈ 320 ms × 10k ≈ 55 min per pass, **≈ 3.6 h** for 4 passes. **Over the 1 h limit.**
- **EEGPT on the Mac with MPS:** ≈ 23.5 ms × 10k × 4 ≈ **16 min**, plus resampling.
- 15a's in-memory recompute of B and C on Colab CPU ≈ 34 ms × 10k × 2 ≈ **11 min**, on every session that runs 15a.

**Proposed decision:** run EEGPT's forward passes on the Mac (MPS) with a standalone script that reads `data/processed_all/` and writes `emb_F*.npz`, which you upload to `results_all/`. LaBraM and everything else stay on Colab CPU.

### 5.4 New order (Colab CPU work first, C retrain last)

| # | Part | Where | Estimate (2-core CPU) |
|---|---|---|---|
| 1 | Cell 5b verification (done; waiting for output) | Colab CPU | ~5 min |
| 2 | **15f** word re-extraction (placed before the GPU gate) | Colab CPU | ~1.5–2 h (the OSF downloads dominate; can resume after a disconnect) |
| 3 | GPU gate → CPU switch; **15g** probes on A, B, C v1 and D (+ word-level on D) | Colab CPU | 15a ~10–20 min; probes ~20–40 min |
| 4 | **15h** ridge + CSLS + paired EEG-vs-noise test + BH-FDR + LOSO CV on A, B, C v1, D | Colab CPU | ~20–40 min; CV ≤ 1 h or skipped |
| 5 | **15e** LaBraM on Colab (~10 min of forward passes); EEGPT forward passes on the Mac with MPS (~16 min), see 5.3b. Then 15g and 15h add the E/F rows. Results are cached per representation, so only the new rows are computed. | Colab CPU (+ Mac for F) | E ~15–30 min, including head evaluation (~30–60 min of MLP fits on CPU); F see 5.3 |
| 6 | **Final** master table, figures, discussion | Colab CPU | ~5–10 min |
| 7 | **Optional C retrain** + FORCE recompute of everything that depends on C | Colab CPU or Mac | SSL 8–15 epochs ≈ 45–90 min; recompute of P5, 15c, P6, 16b, P7, 17d ≈ 1.5–3 h (those cells are not cached per representation, so they recompute A and B as well) → **over 1 h. Recommend running it on the Mac**, or keeping C v1 and listing the leak as a limitation. |

### 5.5 Before each part
I report which cells to run, on which runtime, and in what order (never "Run all" when it would trigger the 4b raw re-downloads). Then I stop and wait for the output.
