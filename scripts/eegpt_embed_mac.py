#!/usr/bin/env python3
"""Representation F (frozen EEGPT) for cell 15e, computed on a Mac (Apple-silicon GPU via MPS, else CPU).

EEGPT is ~14x slower than CBraMod per trial on a 1-thread Colab CPU (~3.6 h for the 4 passes), so its forward
passes run here instead (~15-25 min on an M3 with MPS). Everything else stays in the notebook.

Input  (download from Google Drive, MyDrive/eeg_project/data/processed_all/):
    zuco1_sentences.npz, zuco2_sentences.npz, splits_blocked.json
Output (upload to Google Drive, MyDrive/eeg_project/results_all/):
    emb_F_zuco1.npz, emb_F_zuco2.npz                    clean EEG
    emb_F_ea_zuco1.npz, emb_F_ea_zuco2.npz              clean EEG after Euclidean Alignment
    emb_noise_F_zuco1_blocked.npz, ...zuco2_blocked.npz          noise-input control (P5 recipe)
    emb_noise_F_ea_zuco1_blocked.npz, ...zuco2_blocked.npz       noise-input control after EA
    eegpt_manifest.json                                  versions, shapes, timings
Each .npz holds `embeddings` (N, 2048) float32 plus `subject` and `sentence_id` (cell 15e checks that they match
the notebook's trial order) and `tag` (""), as the notebook's own embedding files.

Model (braindecode 1.8.1, recipe verified in docs/PLAN.md 5.3b): EEGPT built for 19 channels x 512 samples
(2 s at 256 Hz), chan_proj_type="none", pretrained weights from the Hugging Face repo braindecode/eegpt-pretrained
loaded with strict=False except `chans_id` (rebuilt for our 19 10-20 channels). Embedding = encoder features
averaged over the 15 time patches -> 2048 values. The 2 s, 200 Hz windows are resampled to 256 Hz (resample_poly
32/25: 400 -> 512 samples).

Usage:
    python scripts/eegpt_embed_mac.py --data ~/eeg_data/processed_all --out ~/eeg_data/upload
Optional: --device cpu|mps, --batch 64, --datasets zuco1 zuco2, --force (recompute existing files).
Already written files are skipped, so an interrupted run can simply be started again.
"""
import argparse
import json
import platform
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from scipy.signal import resample_poly

warnings.filterwarnings("ignore", category=FutureWarning)

# Same constants as the notebook (cell 9 mapping; cell 15a CH19 fallback)
CH19 = [16, 6, 25, 18, 3, 103, 101, 37, 34, 45, 77, 89, 47, 49, 51, 70, 79, 57, 68]
STD19 = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4", "T8",
         "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]
RES_TAG = "_blocked"


# ---------------- Euclidean Alignment: identical to cell 15e ----------------
def ea_matrices(X, subjects, chans, eps=1e-3, bs=256):
    """Per subject s: W_s = c_s * R_s^(-1/2), R_s = mean trial covariance (X X^T / T) over ALL of the subject's trials
    (label-free), shrunk by eps * mean variance; c_s = sqrt(trace(R_s) / C) keeps the subject's average amplitude, so
    the pretrained encoders see the usual input scale."""
    C = len(chans)
    Rs, ns = {}, {}
    for i in range(0, len(X), bs):
        xb = np.asarray(X[i:i + bs], dtype=np.float64)[:, chans]
        covs = xb @ xb.transpose(0, 2, 1) / xb.shape[-1]
        sb = subjects[i:i + bs]
        for s in np.unique(sb):
            m = sb == s
            Rs[s] = Rs.get(s, 0.0) + covs[m].sum(0)
            ns[s] = ns.get(s, 0) + int(m.sum())
    Ws = {}
    for s in Rs:
        R = Rs[s] / ns[s]
        avg = np.trace(R) / C
        w, V = np.linalg.eigh(R + eps * avg * np.eye(C))
        Ws[s] = (np.sqrt(avg) * (V / np.sqrt(w)) @ V.T).astype(np.float32)
    return Ws


def batches(X, subjects, chans, Ws=None, bs=256):
    """Chunks of X[:, chans] as float32, Euclidean-aligned per subject when Ws is given."""
    for i in range(0, len(X), bs):
        xb = np.asarray(X[i:i + bs], dtype=np.float32)[:, chans]
        if Ws is not None:
            sb = subjects[i:i + bs]
            out = np.empty_like(xb)
            for s in np.unique(sb):
                m = sb == s
                out[m] = np.matmul(Ws[s][None], xb[m])
            xb = out
        yield xb


# ---------------- noise-input control: the P5 recipe (cells 15/15c/15g) ----------------
def train_mask(subject, sentence_id, split):
    return np.isin(subject, split["train_subjects"]) & np.isin(sentence_id, split["train_sentence_ids"])


def noise_X(X105, tr, bs=512):
    """Gaussian EEG, seed 123, with the per-channel mean/std of train subjects x train sentences (all 105 channels, so
    the random stream is the notebook's: generating in chunks along the first axis gives the same numbers)."""
    Xtr = X105[tr].astype(np.float32)
    mu, sd = Xtr.mean((0, 2)), Xtr.std((0, 2))
    del Xtr
    rng = np.random.default_rng(123)
    out = np.empty(X105.shape, dtype=np.float32)
    for i in range(0, len(X105), bs):
        n = min(bs, len(X105) - i)
        out[i:i + n] = rng.standard_normal((n,) + X105.shape[1:]).astype(np.float32) * sd[None, :, None] + mu[None, :, None]
    return out


# ---------------- EEGPT ----------------
def load_eegpt(device):
    import mne
    from braindecode.models import EEGPT
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    info = mne.create_info(STD19, 256.0, "eeg")
    info.set_montage("standard_1020")
    m = EEGPT(n_outputs=1, n_chans=19, chs_info=info["chs"], n_times=512, sfreq=256, chan_proj_type="none").eval()
    ck = load_file(hf_hub_download("braindecode/eegpt-pretrained", "model.safetensors"))
    msd = m.state_dict()
    skip = [k for k in ck if k not in msd or msd[k].shape != ck[k].shape]
    if skip != ["chans_id"] and not (len(skip) == 1 and skip[0].endswith("chans_id")):
        raise RuntimeError(f"unexpected checkpoint mismatch (expected only chans_id): {skip}")
    m.load_state_dict({k: v for k, v in ck.items() if k not in skip}, strict=False)
    same = sum(torch.equal(m.state_dict()[k], v) for k, v in ck.items() if k not in skip)
    if same != len(ck) - len(skip):
        raise RuntimeError(f"only {same} of {len(ck) - len(skip)} checkpoint tensors loaded")
    print(f"EEGPT: {same} of {len(ck)} checkpoint tensors loaded (skipped {skip}); "
          f"chans_id {m.chans_id.flatten().tolist()}")
    return m.to(device), same


@torch.no_grad()
def eegpt_embed(model, X19_iter, device, n_total, label):
    out, done, t0 = [], 0, time.time()
    for xb in X19_iter:
        x256 = resample_poly(xb, 32, 25, axis=-1).astype(np.float32)          # 400 -> 512 samples
        feats = model(torch.from_numpy(x256).to(device), return_features=True)["features"]   # (B, 15, 2048)
        out.append(feats.mean(1).float().cpu().numpy())
        done += len(xb)
        if done % 1024 < len(xb) or done == n_total:
            el = time.time() - t0
            print(f"    {label}: {done}/{n_total} trials, {el / 60:.1f} min, ~{el / done * (n_total - done) / 60:.1f} min left",
                  flush=True)
    return np.concatenate(out).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path, help="folder with zuco*_sentences.npz and splits_blocked.json")
    ap.add_argument("--out", required=True, type=Path, help="folder for the emb_*.npz files (upload these)")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--datasets", nargs="+", default=["zuco1", "zuco2"])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(a.device)
    split_all = json.load(open(a.data / "splits_blocked.json"))
    model, n_loaded = load_eegpt(device)

    import braindecode
    manifest = dict(model="EEGPT (braindecode/eegpt-pretrained), 19 ch x 512 @ 256 Hz, mean over patches",
                    braindecode=braindecode.__version__, torch=torch.__version__, device=str(device),
                    machine=platform.platform(), tensors_loaded=n_loaded, files={})
    t_all = time.time()
    for d in a.datasets:
        z = np.load(a.data / f"{d}_sentences.npz", allow_pickle=True)
        X105 = z["X_105"]
        subject, sentence_id = z["subject"].astype(str), z["sentence_id"].astype(int)
        print(f"[{d}] {len(subject)} trials, X_105 {X105.shape} {X105.dtype}, {len(np.unique(subject))} subjects")
        tr = train_mask(subject, sentence_id, split_all[d])
        Xn = None
        for name, noise, ea in [(f"emb_F_{d}.npz", False, False), (f"emb_F_ea_{d}.npz", False, True),
                                (f"emb_noise_F_{d}{RES_TAG}.npz", True, False), (f"emb_noise_F_ea_{d}{RES_TAG}.npz", True, True)]:
            path = a.out / name
            if path.exists() and not a.force:
                print(f"  [skip] {name} exists")
                manifest["files"][name] = "existing"
                continue
            if noise and Xn is None:
                Xn = noise_X(X105, tr)
            Xsrc = Xn if noise else X105
            Ws = ea_matrices(Xsrc, subject, CH19) if ea else None
            t0 = time.time()
            E = eegpt_embed(model, batches(Xsrc, subject, CH19, Ws, bs=a.batch), device, len(subject), name)
            if not np.isfinite(E).all():
                raise RuntimeError(f"{name}: non-finite embeddings")
            np.savez_compressed(path, embeddings=E, subject=subject, sentence_id=sentence_id, tag="")
            manifest["files"][name] = dict(shape=list(E.shape), minutes=round((time.time() - t0) / 60, 2),
                                           mean=float(E.mean()), std=float(E.std()))
            print(f"  [saved] {name} {E.shape} in {(time.time() - t0) / 60:.1f} min")
        del Xn, X105
    manifest["total_minutes"] = round((time.time() - t_all) / 60, 2)
    json.dump(manifest, open(a.out / "eegpt_manifest.json", "w"), indent=2)
    print(f"[DONE] {manifest['total_minutes']} min. Upload every file in {a.out} to MyDrive/eeg_project/results_all/")


if __name__ == "__main__":
    main()
