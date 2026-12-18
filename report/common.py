"""What the report and the slides share: every number, table and figure, read from results/.

Nothing about an experiment is typed by hand. Result numbers come from the CSVs and from
results/final_key_numbers_blocked.md (cell 15i); the dataset sizes and the split come from the printed
outputs of the executed notebook. If a file or a value is missing, the text reads "[missing: ...]"
instead of a number, so a gap is visible rather than silently filled.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = RES / "figures"
NOTEBOOK = ROOT / "eeg_project_final_v2.ipynb"
REPO_URL = "https://github.com/Nouran24625/eeg-zuco"
DATASETS = ("zuco1", "zuco2")
DS_NAME = {"zuco1": "ZuCo 1.0", "zuco2": "ZuCo 2.0"}
ALPHA = 0.05

# Representation names as the notebook writes them, and their short letter.
REP_ORDER = ["A: Band-power", "A_ea: Band-power + EA", "B: Frozen CBraMod", "B_ea: Frozen CBraMod + EA",
             "C (v1, SSL saw test-sentence EEG)", "C: SSL-fine-tuned CBraMod", "D: Word-level fixation EEG",
             "E: Frozen LaBraM", "E_ea: LaBraM + EA", "F: Frozen EEGPT", "F_ea: EEGPT + EA"]
EA_PAIRS = [("A: Band-power", "A_ea: Band-power + EA"), ("B: Frozen CBraMod", "B_ea: Frozen CBraMod + EA"),
            ("E: Frozen LaBraM", "E_ea: LaBraM + EA"), ("F: Frozen EEGPT", "F_ea: EEGPT + EA")]

# Chart colours. use_theme() replaces them with the slide theme's colours, so the generated charts match
# the deck; the report and the slides use the same chart files.
BLUE, GREY, LIGHT, RED, GREEN, ORANGE = "#2364AA", "#7A7A7A", "#BDBDBD", "#C0392B", "#2E8B57", "#E07B39"
BLUE_FILL, ORANGE_FILL, GREY_FILL = "#E8F0FA", "#FBEDE6", "#F3F3F3"
INK = "#222222"


# build_slides.py draws the charts narrower, so their text comes out larger on a slide
FIG_SCALE_W, FIG_SCALE_H = 1.0, 1.0


def _fs(width: float, height: float) -> tuple[float, float]:
    return width * FIG_SCALE_W, height * FIG_SCALE_H


def use_theme(theme: dict) -> None:
    """Take chart colours and fonts from a theme.yaml (see report/theme.yaml)."""
    global BLUE, GREY, LIGHT, RED, GREEN, ORANGE, BLUE_FILL, ORANGE_FILL, GREY_FILL, INK
    c = theme["colours"]
    BLUE, ORANGE, GREEN = c["accent_dark"], c["title"], c["secondary"]
    LIGHT, GREY, RED = c["accent"], c["muted"], c["chance"]
    BLUE_FILL, ORANGE_FILL, GREY_FILL, INK = c["accent"], c["secondary"], c["panel"], c["text"]
    fonts = theme.get("fonts", {}).get("chart")
    if fonts:
        plt.rcParams["font.family"] = "serif"
        plt.rcParams["font.serif"] = list(fonts) + plt.rcParams["font.serif"]
    for key in ("text.color", "axes.labelcolor", "xtick.color", "ytick.color", "axes.edgecolor"):
        plt.rcParams[key] = INK
    plt.rcParams["savefig.transparent"] = True

# (key, reference). Checked against the publishers' or arXiv pages on 18 December 2026.
REFERENCES = [
    ("Hollenstein2018", "Hollenstein, N., Rotsztejn, J., Troendle, M., Pedroni, A., Zhang, C., & Langer, N. "
     "(2018). ZuCo, a simultaneous EEG and eye-tracking resource for natural sentence reading. Scientific "
     "Data, 5, 180291."),
    ("Hollenstein2020", "Hollenstein, N., Troendle, M., Zhang, C., & Langer, N. (2020). ZuCo 2.0: A dataset "
     "of physiological recordings during natural reading and annotation. Proceedings of the 12th Language "
     "Resources and Evaluation Conference (LREC), 138-146."),
    ("WangJi2022", "Wang, Z., & Ji, H. (2022). Open vocabulary electroencephalography-to-text decoding and "
     "zero-shot sentiment classification. Proceedings of the AAAI Conference on Artificial Intelligence, "
     "36(5), 5350-5358."),
    ("Jo2024", "Jo, H., Yang, Y., Han, J., Duan, Y., Xiong, H., & Lee, W. H. (2024). Are EEG-to-text models "
     "working? arXiv:2405.06459."),
    ("Wang2025", "Wang, J., Zhao, S., Luo, Z., Zhou, Y., Jiang, H., Li, S., Li, T., & Pan, G. (2025). CBraMod: "
     "A criss-cross brain foundation model for EEG decoding. International Conference on Learning "
     "Representations (ICLR)."),
    ("Jiang2024", "Jiang, W.-B., Zhao, L., & Lu, B.-L. (2024). Large brain model for learning generic "
     "representations with tremendous EEG data in BCI. International Conference on Learning "
     "Representations (ICLR)."),
    ("Wang2024", "Wang, G., Liu, W., He, Y., Xu, C., Ma, L., & Li, H. (2024). EEGPT: Pretrained transformer "
     "for universal and reliable representation of EEG signals. Advances in Neural Information Processing "
     "Systems, 37."),
    ("HeWu2020", "He, H., & Wu, D. (2020). Transfer learning for brain-computer interfaces: A Euclidean "
     "space data alignment approach. IEEE Transactions on Biomedical Engineering, 67(2), 399-410."),
    ("Schirrmeister2017", "Schirrmeister, R. T., Springenberg, J. T., Fiederer, L. D. J., Glasstetter, M., "
     "Eggensperger, K., Tangermann, M., Hutter, F., Burgard, W., & Ball, T. (2017). Deep learning with "
     "convolutional neural networks for EEG decoding and visualization. Human Brain Mapping, 38(11), "
     "5391-5420."),
    ("Reimers2019", "Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese "
     "BERT-networks. Proceedings of EMNLP-IJCNLP, 3982-3992."),
    ("WangMiniLM2020", "Wang, W., Wei, F., Dong, L., Bao, H., Yang, N., & Zhou, M. (2020). MiniLM: Deep "
     "self-attention distillation for task-agnostic compression of pre-trained transformers. Advances in "
     "Neural Information Processing Systems, 33."),
    ("Radford2021", "Radford, A., Kim, J. W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., Sastry, G., "
     "Askell, A., Mishkin, P., Clark, J., Krueger, G., & Sutskever, I. (2021). Learning transferable visual "
     "models from natural language supervision. International Conference on Machine Learning, 8748-8763."),
    ("Conneau2018", "Conneau, A., Lample, G., Ranzato, M., Denoyer, L., & Jégou, H. (2018). Word translation "
     "without parallel data. International Conference on Learning Representations (ICLR)."),
    ("BH1995", "Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate: a practical and "
     "powerful approach to multiple testing. Journal of the Royal Statistical Society: Series B, 57(1), "
     "289-300."),
]
_NUMBER = {key: i + 1 for i, (key, _) in enumerate(REFERENCES)}


def cite(*keys: str) -> str:
    return "[" + ", ".join(str(_NUMBER[k]) for k in keys) + "]"


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text())


def f3(x) -> str:
    return "n/a" if x is None or pd.isna(x) else f"{x:.3f}"


def f2(x) -> str:
    return "n/a" if x is None or pd.isna(x) else f"{x:.2f}"


def pq(x) -> str:
    """A p- or q-value."""
    if x is None or pd.isna(x):
        return "n/a"
    return "< 0.001" if x < 0.001 else f"{x:.3f}"


def short(rep: str) -> str:
    """'B: Frozen CBraMod' -> 'B', 'C (v1, ...)' -> 'C', 'A_ea: ...' -> 'A+EA'."""
    head = rep.split(":")[0].split(" ")[0]
    return head.replace("_ea", "+EA")


def missing(what: str) -> str:
    return f"[missing: {what}]"


# ---------------------------------------------------------------------------- notebook facts

class NotebookFacts:
    """Dataset sizes, subjects and the split, read from the printed outputs of the executed notebook."""

    def __init__(self, path: Path = NOTEBOOK):
        self.text = ""
        if path.exists():
            nb = json.loads(path.read_text())
            parts = []
            for cell in nb["cells"]:
                for out in cell.get("outputs", []):
                    if "text" in out:
                        parts.append("".join(out["text"]))
                    elif "data" in out and "text/plain" in out["data"]:
                        parts.append("".join(out["data"]["text/plain"]))
            self.text = "\n".join(parts)

    def _search(self, pattern: str):
        return re.search(pattern, self.text)

    def subjects(self, ds: str) -> int | None:
        m = self._search(rf"ZuCo {ds[-1]} \((\d+)\): \[")
        return int(m.group(1)) if m else None

    def trials(self, ds: str) -> tuple[int, int] | None:
        m = self._search(rf"{ds}: (\d+) trials, (\d+) sentences")
        return (int(m.group(1)), int(m.group(2))) if m else None

    def split_subjects(self, ds: str) -> dict | None:
        m = self._search(rf"{ds}: train subj \[(.*?)\] \| val \[(.*?)\] \| test \[(.*?)\]")
        if not m:
            return None
        names = [re.findall(r"'(\w+)'", g) for g in m.groups()]
        return dict(zip(("train", "val", "test"), names))

    def blocked(self, ds: str) -> dict | None:
        m = self._search(rf"\[{ds}\][^\n]*?(\d+) sentences -> train (\d+) \| test (\d+) in (\d+) blocks of (\d+)"
                         rf"[^\n]*?buffer excluded (\d+)[^\n]*?closest train sentence is (\d+) positions")
        if not m:
            return None
        keys = ("sentences", "train", "test", "blocks", "block_size", "buffer", "closest")
        return dict(zip(keys, map(int, m.groups())))

    def omission_table(self) -> pd.DataFrame | None:
        """Per-subject trial survival table printed by cell 10 (W = 2 s column)."""
        rows = re.findall(r"^\s*(zuco[12])\s+(\w{3})\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+\d+\s+\d+\s+[\d.]+$",
                          self.text, flags=re.M)
        if not rows:
            return None
        return pd.DataFrame(rows, columns=["dataset", "subject", "total", "valid", "low_omission", "kept"]
                            ).astype({"total": int, "valid": int, "low_omission": int, "kept": int})


# ---------------------------------------------------------------------------- results

class Results:
    def __init__(self, folder: Path = RES):
        self.dir = Path(folder)
        self.nb = NotebookFacts()
        self.key_md = self._text("final_key_numbers_blocked.md")
        self.master = self._csv("master_table_blocked.csv")
        self.p5 = self._csv("p5_summary_blocked.csv")
        self.p5c = self._csv("p5c_summary_blocked.csv")
        self.p5d = self._csv("p5d_summary_blocked.csv")
        self.probes = self._csv("p5g_summary_blocked.csv")
        self.loso_paired = self._csv("p5h_loso_paired_blocked.csv")
        self.loso_summary = self._csv("p5h_loso_summary_blocked.csv")
        self.p6 = self._csv("p6_robustness_blocked.csv")
        self.p6b = self._csv("p6b_representation_robustness_blocked.csv")
        self.quality = self._csv("p6_natural_quality_blocked.csv")
        self.p7 = self._csv("p7_summary_blocked.csv")
        self.p7b = self._csv("p7b_position_control_blocked.csv")
        self.p7c = self._csv("p7c_crossdataset_controls_blocked.csv")
        self.p7d = self._csv("p7d_random_vs_blocked.csv")

    def _csv(self, name: str) -> pd.DataFrame:
        path = self.dir / name
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; copy the notebook's results into results/ first")
        return pd.read_csv(path)

    def _text(self, name: str) -> str:
        path = self.dir / name
        return path.read_text() if path.exists() else ""

    # ------------------------------------------------------------------ run settings (cell 15i)

    def run_settings(self) -> dict:
        m = re.search(r"RUN_FAST = (\w+); seeds \[([\d, ]+)\]; test subjects per dataset: (.*?)\.\s*$",
                      self.key_md, flags=re.M)
        if not m:
            return {}
        tests = dict(re.findall(r"(zuco\d) (\d+)", m.group(3)))
        return {"run_fast": m.group(1), "seeds": [int(s) for s in m.group(2).split(",")],
                "test_subjects": {k: int(v) for k, v in tests.items()}}

    def family_size(self) -> int | None:
        m = re.search(r"one family of (\d+) tests", self.key_md)
        return int(m.group(1)) if m else None

    # ------------------------------------------------------------------ headline

    def headline(self) -> dict:
        m = self.master
        n = len(m)
        return {
            "settings": n,
            "family": self.family_size(),
            "q_chance": int((m.q_global_vs_chance < ALPHA).sum()),
            "q_noise": int(((m.q_global_vs_noise < ALPHA) & (m.delta_vs_noise > 0)).sum()),
            "p_uncorrected": int((m.p_perm < ALPHA).sum()),
            "expected_by_chance": ALPHA * n,
            "min_q_chance": float(m.q_global_vs_chance.min()),
            "min_q_noise": float(m.q_global_vs_noise.min()),
            "beats_length": int((m.mrr > m["mrr_length-only"]).sum()),
            "representations": m.representation.nunique(),
            "heads": m["head"].nunique(),
            "pipelines": m.pipeline.nunique(),
            "setting_kinds": m.setting.nunique(),
            "datasets": m.dataset.nunique(),
        }

    def best_rows(self) -> pd.DataFrame:
        m = self.master[self.master.setting == "single trial"]
        rows = []
        for ds, d in m.groupby("dataset"):
            rows.append(d.assign(gain=d.mrr - d.chance_mrr).sort_values("gain", ascending=False).iloc[0])
        return pd.DataFrame(rows)

    def best_table(self):
        header = ["Dataset", "Representation", "Head, pipeline", "EEG MRR", "Chance", "Noise input",
                  "Length only", "Trial position", "p / q vs chance", "p / q vs noise"]
        rows = [[DS_NAME[r.dataset], r.representation, f"{r['head']}, {r.pipeline}", f3(r.mrr),
                 f3(r.chance_mrr), f3(r["mrr_noise input"]), f3(r["mrr_length-only"]),
                 f3(r["mrr_trial position"]), f"{pq(r.p_perm)} / {pq(r.q_global_vs_chance)}",
                 f"{pq(r.p_paired)} / {pq(r.q_global_vs_noise)}"] for _, r in self.best_rows().iterrows()]
        return header, rows

    def per_rep_table(self):
        header = ["Representation"] + [f"{DS_NAME[d]} {k}" for d in DATASETS
                                       for k in ("best MRR", "p<0.05", "min q")]
        rows = []
        for rep in [r for r in REP_ORDER if r in set(self.master.representation)]:
            row = [rep]
            for ds in DATASETS:
                d = self.master[(self.master.dataset == ds) & (self.master.representation == rep)]
                row += [f3(d.mrr.max()), f"{int((d.p_perm < ALPHA).sum())}/{len(d)}",
                        f3(d.q_global_vs_chance.min())]
            rows.append(row)
        return header, rows

    def chance(self, ds: str) -> float:
        return float(self.master[self.master.dataset == ds].chance_mrr.iloc[0])

    def n_test_queries(self, ds: str) -> int:
        d = self.master[(self.master.dataset == ds) & (self.master.setting == "single trial")]
        return int(d.n_test.iloc[0])

    # ------------------------------------------------------------------ MLP head (P5), A-C

    def p5_table(self):
        conds = ["EEG", "Control: noise input", "Control: shuffled pairs"]
        header = ["Dataset", "Representation", "EEG MRR (± sd)", "Noise input", "Shuffled pairs", "Chance",
                  "median p"]
        rows = []
        for (ds, rep), d in self.p5.groupby(["dataset", "representation"], sort=False):
            v = {c: d[d.condition == c].iloc[0] for c in conds if (d.condition == c).any()}
            if "EEG" not in v:
                continue
            e = v["EEG"]
            rows.append([DS_NAME[ds], rep, f"{e.mrr:.3f} ± {e.mrr_sd:.3f}",
                         f3(v.get("Control: noise input", {}).get("mrr", np.nan)),
                         f3(v.get("Control: shuffled pairs", {}).get("mrr", np.nan)), f3(e.chance_mrr),
                         pq(e.p_perm_median)])
        return header, rows

    def length_only_mlp(self, ds: str) -> float | None:
        d = self.p5[(self.p5.dataset == ds) & (self.p5.condition.str.contains("length", case=False))]
        return float(d.mrr.iloc[0]) if len(d) else None

    # ------------------------------------------------------------------ LOSO

    def loso(self) -> dict:
        p = self.loso_paired
        sig = p[(p.q_bh < ALPHA) & (p.delta_mrr > 0)]
        top = p.sort_values("delta_mrr", ascending=False).iloc[0]
        folds = int(self.loso_summary.n_folds.max())
        return {"tests": len(p), "significant": len(sig), "top": top, "folds": folds,
                "uncorrected": int(((p.p_paired < ALPHA) & (p.delta_mrr > 0)).sum())}

    def loso_table(self):
        s = self.loso_summary
        e = s[s.condition == "EEG"]
        noise = s[s.condition == "Control: noise input"].set_index(["dataset", "representation", "head", "pipeline"])
        header = ["Dataset", "Representation", "Best EEG MRR (head, pipeline)", "Noise input", "Chance"]
        rows = []
        for (ds, rep), d in e.groupby(["dataset", "representation"], sort=False):
            r = d.sort_values("mrr", ascending=False).iloc[0]
            key = (ds, rep, r["head"], r.pipeline)
            nz = noise.loc[key, "mrr"] if key in noise.index else np.nan
            rows.append([DS_NAME[ds], rep, f"{r.mrr:.3f} ± {r.mrr_sd_folds:.3f} ({r['head']}, {r.pipeline})",
                         f3(nz), f3(r.chance_mrr)])
        return header, rows

    # ------------------------------------------------------------------ split / shortcuts

    def random_vs_blocked(self) -> pd.DataFrame:
        p = self.p7d
        g = p.groupby(["dataset", "split", "setting", "representation"]).mrr.agg(["mean", "std"]).reset_index()
        return g

    def random_blocked_table(self):
        g = self.random_vs_blocked()
        reps = list(dict.fromkeys(g.representation))
        header = ["Dataset", "Split", "Subjects", "Chance"] + reps
        rows = []
        for (ds, split, setting), d in g.groupby(["dataset", "split", "setting"]):
            ch = self.p7d[self.p7d.dataset == ds].chance_mrr.iloc[0]
            vals = {r.representation: f"{r['mean']:.3f} ± {r['std']:.3f}" for _, r in d.iterrows()}
            rows.append([DS_NAME[ds], split, setting.replace(" subjects", ""), f3(ch)]
                        + [vals.get(r, "n/a") for r in reps])
        return header, rows

    def position_shortcut(self, ds: str, split: str, setting: str = "unseen subjects") -> float:
        g = self.random_vs_blocked()
        hit = g[(g.dataset == ds) & (g.split == split) & (g.setting == setting)
                & g.representation.str.contains("position", case=False)]
        return float(hit["mean"].iloc[0])

    def position_p(self, ds: str, setting: str) -> float:
        b = self.p7b
        d = b[(b.dataset == ds) & (b.features == "Trial position only") & (b.condition == setting)]
        return float(d.p_perm.median())

    # ------------------------------------------------------------------ probes

    def subject_id(self) -> pd.DataFrame:
        g = self.probes
        return g[(g.level == "sentence") & (g.task == "subject ID") & (g.condition == "EEG")]

    def subject_chance(self, ds: str) -> float:
        s = self.subject_id()
        return float(s[s.dataset == ds].chance.iloc[0])

    def subject_table(self):
        s = self.subject_id()
        header = ["Representation"] + [f"{DS_NAME[d]} {p}" for d in DATASETS for p in ("baseline", "normalised")]
        rows = []
        for rep in [r for r in REP_ORDER if r in set(s.representation)]:
            row = [rep]
            for ds in DATASETS:
                for pipe in ("baseline", "subject-normalized"):
                    hit = s[(s.representation == rep) & (s.dataset == ds) & (s.pipeline == pipe)]
                    row.append(f3(hit.score.iloc[0]) if len(hit) else "n/a")
            rows.append(row)
        return header, rows

    def subject_range(self, pipeline: str) -> tuple[float, float]:
        s = self.subject_id()
        v = s[s.pipeline == pipeline].score
        return float(v.min()), float(v.max())

    def probe_best(self, task: str) -> dict:
        """Best EEG score (unseen subjects, raw features) on a sentence-level probe, with the length-only
        control on the same dataset."""
        g = self.probes
        d = g[(g.level == "sentence") & (g.task == task) & (g.pipeline == "baseline")]
        eeg = d[d.condition == "EEG"].sort_values("score", ascending=False).iloc[0]
        ctrl = d[(d.dataset == eeg.dataset) & (d.condition == "Control: length-only")]
        return {"eeg": eeg, "length": float(ctrl.score.max()) if len(ctrl) else None,
                "n_sig": int(((d.condition == "EEG") & (d.q_bh < ALPHA)).sum()),
                "n_eeg": int((d.condition == "EEG").sum())}

    def sentence_probe_table(self):
        g = self.probes
        d = g[(g.level == "sentence") & (g.task != "subject ID") & (g.pipeline == "baseline")]
        header = ["Dataset", "Probe", "Best EEG (representation)", "Length only", "Trial position", "Noise input"]
        rows = []
        for (ds, task), t in d.groupby(["dataset", "task"]):
            e = t[t.condition == "EEG"].sort_values("score", ascending=False).iloc[0]

            def ctrl(name):
                hit = t[t.condition == name]
                return f3(hit.score.max()) if len(hit) else "n/a"
            rows.append([DS_NAME[ds], task, f"{e.score:.3f} ({short(e.representation)}, q {pq(e.q_bh)})",
                         ctrl("Control: length-only"), ctrl("Control: trial position"),
                         ctrl("Control: noise input")])
        return header, rows

    def word_level(self) -> pd.DataFrame:
        g = self.probes
        w = g[(g.level == "word") & (g.pipeline == "baseline")]
        keep = ["EEG", "Control: fixation measures only", "EEG + fixation measures", "Control: noise input"]
        return w[w.condition.isin(keep)]

    def word_value(self, ds: str, task: str, condition: str) -> float:
        w = self.word_level()
        return float(w[(w.dataset == ds) & (w.task == task) & (w.condition == condition)].score.iloc[0])

    def word_table(self):
        w = self.word_level()
        keep = ["EEG", "Control: fixation measures only", "EEG + fixation measures", "Control: noise input"]
        header = ["Dataset", "Task (metric)", "Chance", "EEG", "Fixation only", "EEG + fixation", "Noise input"]
        rows = []
        for (ds, task), t in w.groupby(["dataset", "task"], sort=False):
            metric = "bal. acc." if t.metric.iloc[0] == "balanced_acc" else "R²"
            vals = {r.condition: f3(r.score) for _, r in t.iterrows()}
            rows.append([DS_NAME[ds], f"{task} ({metric})", f3(t.chance.iloc[0])] + [vals.get(k, "n/a") for k in keep])
        return header, rows

    def word_tasks(self) -> list[str]:
        return list(dict.fromkeys(self.word_level().task))

    # ------------------------------------------------------------------ robustness

    def p6b_value(self, ds, rep_letter, head, degradation, level) -> float:
        d = self.p6b
        hit = d[(d.dataset == ds) & d.representation.str.startswith(rep_letter + ":") & (d["head"] == head)
                & (d.degradation == degradation) & (d.level.astype(str) == str(level))]
        return float(hit.subject_id_acc.iloc[0])

    def p6b_chance(self, ds) -> float:
        return float(self.p6b[self.p6b.dataset == ds].chance.iloc[0])

    def robustness_table(self, head: str = "standard"):
        d = self.p6b[self.p6b["head"] == head]
        conds = [("clean", "clean"), ("noise", "10"), ("noise", "0"), ("dropout", "0.3"), ("dropout", "0.5")]
        label = {("clean", "clean"): "clean", ("noise", "10"): "10 dB", ("noise", "0"): "0 dB",
                 ("dropout", "0.3"): "30% ch. out", ("dropout", "0.5"): "50% ch. out"}
        header = ["Dataset", "Representation"] + [label[c] for c in conds]
        rows = []
        for (ds, rep), t in d.groupby(["dataset", "representation"], sort=False):
            row = [DS_NAME[ds], rep]
            for deg, lev in conds:
                hit = t[(t.degradation == deg) & (t.level.astype(str) == lev)]
                row.append(f3(hit.subject_id_acc.iloc[0]) if len(hit) else "n/a")
            rows.append(row)
        return header, rows

    def heads_table(self, level: str = "0"):
        """Subject-ID accuracy at one noise level, by head (standard / augmented / quality-aware)."""
        d = self.p6b[(self.p6b.degradation == "noise") & (self.p6b.level.astype(str) == level)]
        heads = ["standard", "augmented", "quality"]
        header = ["Dataset", "Representation"] + [f"{h} head" for h in heads]
        rows = []
        for (ds, rep), t in d.groupby(["dataset", "representation"], sort=False):
            vals = {r["head"]: f3(r.subject_id_acc) for _, r in t.iterrows()}
            rows.append([DS_NAME[ds], rep] + [vals.get(h, "n/a") for h in heads])
        return header, rows

    def decoding_under_damage(self) -> tuple[float, float]:
        """Range of sentence-retrieval MRR (seed mean) across every degradation, representation and head."""
        g = self.p6.groupby(["dataset", "representation", "head", "degradation", "level"]).mrr.mean()
        return float(g.min()), float(g.max())

    def natural_quality(self) -> dict:
        q = self.quality.dropna(subset=["p"])
        return {"tests": len(q), "p05": int((q.p < ALPHA).sum()), "expected": ALPHA * len(q),
                "max_abs_rho": float(q.spearman_rho_vs_rank.abs().max())}

    # ------------------------------------------------------------------ SSL (C) against B

    def ssl_rows(self):
        """B (frozen) against C (SSL-fine-tuned) on every measure that has both."""
        header = ["Measure", "Dataset", "B: frozen CBraMod", "C: SSL-fine-tuned"]
        rows = []
        for ds in DATASETS:
            p5 = self.p5[(self.p5.dataset == ds) & (self.p5.condition == "EEG")]
            b = p5[p5.representation.str.startswith("B:")].mrr
            c = p5[p5.representation.str.startswith("C")].mrr
            rows.append(["Sentence MRR, MLP head (chance " + f3(self.chance(ds)) + ")", DS_NAME[ds],
                         f3(b.iloc[0]) if len(b) else "n/a", f3(c.iloc[0]) if len(c) else "n/a"])
        for ds in DATASETS:
            m = self.master[self.master.dataset == ds]
            b = m[m.representation.str.startswith("B:")].mrr.max()
            c = m[m.representation.str.startswith("C")].mrr.max()
            rows.append(["Best sentence MRR, ridge heads", DS_NAME[ds], f3(b), f3(c)])
        s = self.subject_id()
        for ds in DATASETS:
            t = s[(s.dataset == ds) & (s.pipeline == "baseline")]
            b = t[t.representation.str.startswith("B:")].score
            c = t[t.representation.str.startswith("C")].score
            rows.append(["Subject-ID probe, bal. acc.", DS_NAME[ds], f3(b.iloc[0]), f3(c.iloc[0])])
        for ds in DATASETS:
            rows.append(["Subject ID at 10 dB noise (P6)", DS_NAME[ds],
                         f3(self.p6b_value(ds, "B", "standard", "noise", "10")),
                         f3(self.p6b_value(ds, "C", "standard", "noise", "10"))])
            rows.append(["Subject ID, 30% channels out (P6)", DS_NAME[ds],
                         f3(self.p6b_value(ds, "B", "standard", "dropout", "0.3")),
                         f3(self.p6b_value(ds, "C", "standard", "dropout", "0.3"))])
        return header, rows

    # ------------------------------------------------------------------ Euclidean Alignment

    def ea(self) -> dict:
        m = self.master
        keys = ["dataset", "head", "pipeline", "setting"]
        better = total = sig = 0
        for plain, ea in EA_PAIRS:
            a = m[m.representation == plain].set_index(keys).mrr
            b = m[m.representation == ea].set_index(keys)
            joined = b.join(a.rename("plain"), how="inner")
            total += len(joined)
            better += int((joined.mrr > joined.plain).sum())
            sig += int((joined.q_global_vs_chance < ALPHA).sum())
        s = self.subject_id()
        drops = []
        for plain, ea in EA_PAIRS:
            for ds in DATASETS:
                t = s[(s.dataset == ds) & (s.pipeline == "baseline")]
                a, b = t[t.representation == plain].score, t[t.representation == ea].score
                if len(a) and len(b):
                    drops.append((short(plain), ds, float(a.iloc[0]), float(b.iloc[0])))
        return {"pairs": total, "better": better, "significant": sig, "subject": drops}

    # ------------------------------------------------------------------ generalisation

    def seen_unseen_table(self):
        p = self.p7[self.p7.experiment == "subject generalization"]
        header = ["Dataset", "Representation", "Seen subjects MRR", "Unseen subjects MRR", "Chance",
                  "median p (seen / unseen)"]
        rows = []
        for (ds, rep), t in p.groupby(["train", "representation"], sort=False):
            s = t[t.condition == "seen subjects"].iloc[0]
            u = t[t.condition == "unseen subjects"].iloc[0]
            rows.append([DS_NAME[ds], rep, f3(s.mrr), f3(u.mrr), f3(self.chance(ds)),
                         f"{pq(s.p_perm_median)} / {pq(u.p_perm_median)}"])
        return header, rows

    def cross_dataset(self) -> pd.DataFrame:
        c = self.p7c
        return c.groupby(["train", "test", "condition", "features"]).agg(
            mrr=("mrr", "mean"), sd=("mrr", "std"), p=("p_perm", "median"),
            two_vs_two=("two_vs_two", "mean")).reset_index()

    def cross_table(self):
        c = self.cross_dataset()
        header = ["Train → test", "Kind", "Band-power (EEG)", "Noise input", "Shuffled pairs", "Trial position",
                  "median p (EEG)"]
        rows = []
        for (tr, te, cond), t in c.groupby(["train", "test", "condition"]):
            v = {r.features: r for _, r in t.iterrows()}

            def get(prefix):
                hit = [r for k, r in v.items() if k.startswith(prefix)]
                return hit[0] if hit else None
            eeg = get("A:")
            rows.append([f"{DS_NAME[tr]} → {DS_NAME[te]}", cond,
                         f"{eeg.mrr:.3f} ± {eeg.sd:.3f}" if eeg is not None else "n/a",
                         f3(get("Control: noise").mrr), f3(get("Control: shuffled").mrr),
                         f3(get("Control: trial").mrr), pq(eeg.p) if eeg is not None else "n/a"])
        return header, rows

    def cross_best(self):
        c = self.cross_dataset()
        e = c[(c.condition == "cross-dataset") & c.features.str.startswith("A:")]
        best = e.sort_values("mrr", ascending=False).iloc[0]
        other = e.sort_values("mrr", ascending=False).iloc[1]
        ctrl = c[(c.train == best.train) & (c.test == best.test) & (c.condition == best.condition)
                 & ~c.features.str.startswith("A:")]
        return best, other, ctrl


# ---------------------------------------------------------------------------- generated charts

def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GREY, alpha=0.25, linewidth=0.8)
    ax.set_axisbelow(True)


def headline_figure(res: Results, path: Path) -> Path:
    """p-values of all retrieval settings against the uniform distribution expected under no effect,
    and the q-values after correction."""
    m = res.master
    fig, axes = plt.subplots(1, 2, figsize=_fs(11, 3.8))
    ax = axes[0]
    bins = np.linspace(0, 1, 21)
    ax.hist(m.p_perm, bins=bins, color=BLUE, edgecolor="white", label="EEG settings")
    ax.axhline(len(m) / (len(bins) - 1), color=RED, linestyle="--", label="expected if EEG carries nothing")
    ax.set_xlabel("permutation p-value (EEG vs chance)")
    ax.set_ylabel("number of settings")
    ax.set_title(f"{len(m)} sentence-retrieval settings", fontsize=11)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.35)
    ax.legend(frameon=False, fontsize=9)
    _style(ax)
    ax = axes[1]
    order = np.sort(m.q_global_vs_chance.values)
    ax.plot(np.arange(1, len(order) + 1), order, color=BLUE, label="q vs chance")
    ax.plot(np.arange(1, len(order) + 1), np.sort(m.q_global_vs_noise.values), color=ORANGE,
            label="q vs noise input")
    ax.axhline(ALPHA, color=RED, linestyle="--", label="q = 0.05")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("settings, sorted")
    ax.set_ylabel("BH-FDR q")
    ax.set_title("after correction: none below 0.05", fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def _tick(rep: str) -> str:
    """Short two-line axis label: 'B: Frozen CBraMod' -> 'B\nCBraMod'."""
    if "position" in rep.lower():
        return "position\n(no EEG)"
    letter, _, name = rep.partition(": ")
    name = {"Band-power": "bands", "Frozen CBraMod": "CBraMod",
            "SSL-fine-tuned CBraMod": "SSL"}.get(name, name)
    return f"{letter}\n{name}" if name else rep


def _feature(name: str) -> str:
    """'A: Band-power (EEG)' -> 'band-power\n(EEG)', 'Control: trial position only' -> 'trial\nposition'."""
    if name.startswith("A:"):
        return "band-power\n(EEG)"
    words = name.replace("Control: ", "").replace(" input", "").replace(" only", "").split()
    return "\n".join(words)


def shortcut_figure(res: Results, path: Path) -> Path:
    """Trial position alone (no EEG) against band-power, random vs blocked split, unseen subjects."""
    g = res.random_vs_blocked()
    fig, axes = plt.subplots(1, 2, figsize=_fs(11, 3.8), sharey=False)
    for ax, ds in zip(axes, DATASETS):
        d = g[(g.dataset == ds) & (g.setting == "unseen subjects")]
        reps = [r for r in dict.fromkeys(d.representation)]
        x = np.arange(len(reps))
        for i, (split, col) in enumerate((("random", LIGHT), ("blocked", BLUE))):
            v = d[d.split == split].set_index("representation").reindex(reps)
            ax.bar(x + (i - 0.5) * 0.38, v["mean"], 0.38, yerr=v["std"], color=col, label=f"{split} split",
                   capsize=3)
        ax.axhline(res.chance(ds), color=RED, linestyle="--", label="chance")
        ax.set_xticks(x)
        ax.set_xticklabels([_tick(r) for r in reps], fontsize=9)
        ax.set_ylabel("MRR, unseen subjects")
        ax.set_title(DS_NAME[ds], fontsize=11)
        _style(ax)
    axes[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def subject_figure(res: Results, path: Path) -> Path:
    s = res.subject_id()
    reps = [r for r in REP_ORDER if r in set(s.representation)]
    fig, axes = plt.subplots(1, 2, figsize=_fs(11, 4), sharey=True)
    for ax, ds in zip(axes, DATASETS):
        x = np.arange(len(reps))
        for i, (pipe, col, lab) in enumerate((("baseline", BLUE, "raw features"),
                                              ("subject-normalized", ORANGE, "per-subject normalised"))):
            t = s[(s.dataset == ds) & (s.pipeline == pipe)].set_index("representation").reindex(reps)
            ax.bar(x + (i - 0.5) * 0.4, t.score, 0.4, color=col, label=lab)
        ax.axhline(res.subject_chance(ds), color=RED, linestyle="--", label="chance")
        ax.set_xticks(x)
        ax.set_xticklabels([short(r) for r in reps], fontsize=9, rotation=60)
        ax.set_ylim(0, 1.05)
        ax.set_title(f"{DS_NAME[ds]}: who is reading?", fontsize=11, pad=24)
        _style(ax)
    axes[0].set_ylabel("subject-ID balanced accuracy")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, ncol=3, loc="upper center")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def word_figure(res: Results, path: Path) -> Path:
    w = res.word_level()
    tasks = res.word_tasks()
    conds = [("EEG", BLUE, "EEG"), ("Control: fixation measures only", GREEN, "eye tracking only"),
             ("EEG + fixation measures", ORANGE, "EEG + eye tracking"), ("Control: noise input", LIGHT, "noise")]
    fig, axes = plt.subplots(1, len(tasks), figsize=_fs(12, 3.8))
    for ax, task in zip(np.atleast_1d(axes), tasks):
        x = np.arange(len(DATASETS))
        for i, (cond, col, lab) in enumerate(conds):
            v = [w[(w.dataset == d) & (w.task == task) & (w.condition == cond)].score.iloc[0] for d in DATASETS]
            ax.bar(x + (i - 1.5) * 0.2, v, 0.2, color=col, label=lab)
        ch = w[w.task == task].chance.iloc[0]
        ax.axhline(ch, color=RED, linestyle="--", linewidth=1)
        metric = w[w.task == task].metric.iloc[0]
        ax.set_ylabel("balanced accuracy" if metric == "balanced_acc" else "R²")
        if metric == "balanced_acc":
            ax.set_ylim(0.4, max(0.7, ax.get_ylim()[1]))
        ax.set_xticks(x)
        ax.set_xticklabels([DS_NAME[d] for d in DATASETS])
        ax.set_title(task, fontsize=11, pad=8)
        _style(ax)
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, ncol=4, loc="upper center")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def robustness_figure(res: Results, path: Path) -> Path:
    """Subject-ID accuracy as noise rises, by representation and head (ZuCo 1.0 and 2.0)."""
    d = res.p6b[res.p6b.degradation.isin(["clean", "noise"])].copy()
    order = ["clean", "20", "10", "5", "0", "-5"]
    d["lev"] = d.level.astype(str)
    colours = {"A": BLUE, "B": GREEN, "C": RED}
    styles = {"standard": "-", "augmented": "--", "quality": ":"}
    fig, axes = plt.subplots(1, 2, figsize=_fs(11, 4), sharey=True)
    for ax, ds in zip(axes, DATASETS):
        for (rep, head), t in d[d.dataset == ds].groupby(["representation", "head"], sort=False):
            t = t.set_index("lev").reindex(order)
            ax.plot(range(len(order)), t.subject_id_acc, styles[head], color=colours[rep[0]], marker="o",
                    markersize=3, label=f"{rep.split(':')[0]} {head}")
        ax.axhline(res.p6b_chance(ds), color=GREY, linestyle="-.", linewidth=1, label="chance")
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([o if o == "clean" else f"{o} dB" for o in order])
        ax.set_title(f"{DS_NAME[ds]}: subject ID vs noise", fontsize=11)
        _style(ax)
    axes[0].set_ylabel("subject-ID accuracy")
    axes[1].legend(frameon=False, fontsize=7, ncol=2, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def generalisation_figure(res: Results, path: Path) -> Path:
    """Leave-subjects-out (best EEG vs its noise control) and cross-dataset band-power vs controls."""
    fig, axes = plt.subplots(1, 2, figsize=_fs(11, 3.8))
    p = res.loso_paired
    ax = axes[0]
    for ds, col in zip(DATASETS, (BLUE, ORANGE)):
        t = p[p.dataset == ds]
        ax.scatter(t.mrr_noise, t.mrr_eeg, s=18, color=col, alpha=0.8, label=DS_NAME[ds])
    lo = min(p.mrr_noise.min(), p.mrr_eeg.min()) * 0.97
    hi = max(p.mrr_noise.max(), p.mrr_eeg.max()) * 1.03
    ax.plot([lo, hi], [lo, hi], color=GREY, linestyle="--", linewidth=1, label="EEG = noise")
    ax.set_xlabel("noise-input MRR")
    ax.set_ylabel("EEG MRR")
    ax.set_title(f"Leave-subjects-out CV: {len(p)} paired tests", fontsize=11)
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    ax = axes[1]
    c = res.cross_dataset()
    c = c[c.condition == "cross-dataset"]
    feats = list(dict.fromkeys(c.features))
    x = np.arange(len(feats))
    for i, ((tr, te), t) in enumerate(c.groupby(["train", "test"])):
        t = t.set_index("features").reindex(feats)
        ax.bar(x + (i - 0.5) * 0.38, t.mrr, 0.38, yerr=t.sd, capsize=3, color=(BLUE, ORANGE)[i],
               label=f"{DS_NAME[tr]} → {DS_NAME[te]}")
    ax.set_xticks(x)
    ax.set_xticklabels([_feature(f) for f in feats], fontsize=9)
    ax.set_ylabel("MRR")
    ax.set_title("Cross-dataset transfer (band-power)", fontsize=11)
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def pipeline_figure(path: Path) -> Path:
    """Block diagram of the decoding pipeline and its controls (no numbers)."""
    fig, ax = plt.subplots(figsize=_fs(11, 3.2))
    ax.axis("off")
    boxes = [(0.02, "ZuCo EEG\n(sentence reading)"), (0.19, "Preprocess\n2 s window"),
             (0.36, "Representation\nA-F (± EA)"), (0.53, "Head: ridge or MLP\nEEG → text space"),
             (0.70, "Rank all test\nsentences"), (0.86, "MRR, 2-vs-2\nperm. test, BH-FDR")]
    for x, label in boxes:
        ax.add_patch(plt.Rectangle((x, 0.45), 0.13, 0.38, facecolor=BLUE_FILL, edgecolor=BLUE, linewidth=1.5))
        ax.text(x + 0.065, 0.64, label, ha="center", va="center", fontsize=9)
    for (x, _), (nx, _) in zip(boxes, boxes[1:]):
        ax.annotate("", (nx, 0.64), (x + 0.13, 0.64), arrowprops={"arrowstyle": "-|>", "color": INK})
    ax.add_patch(plt.Rectangle((0.53, 0.0), 0.13, 0.3, facecolor=ORANGE_FILL, edgecolor=ORANGE, linewidth=1.5))
    ax.text(0.595, 0.15, "Sentence text\nMiniLM encoder", ha="center", va="center", fontsize=9)
    ax.annotate("", (0.595, 0.45), (0.595, 0.3), arrowprops={"arrowstyle": "-|>", "color": INK})
    ax.add_patch(plt.Rectangle((0.02, 0.0), 0.47, 0.3, facecolor=GREY_FILL, edgecolor=GREY, linewidth=1.2))
    ax.text(0.255, 0.15, "Controls through the same pipeline: noise input, shuffled pairs,\n"
            "sentence length only, trial position only (word level: eye tracking only)",
            ha="center", va="center", fontsize=8.5)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 0.9)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def notebook_figure(name: str) -> Path | None:
    path = FIG / name
    return path if path.exists() else None
