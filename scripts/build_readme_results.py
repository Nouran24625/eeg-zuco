"""Fill the results section of README.md from the saved result files in results/.

Every number in that section is read from a CSV or from final_key_numbers_blocked.md, which cell 15i
of the notebook generates. Nothing is typed by hand. Run from the repository root:

    python scripts/build_readme_results.py

The script replaces the text between the RESULTS:START and RESULTS:END markers in README.md.
"""
from pathlib import Path
import re

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
README = ROOT / "README.md"
START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"


def f3(x):
    return "" if pd.isna(x) else f"{x:.3f}"


def table(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def headline(key_md):
    m = re.search(r"Retrieval tests in the master table: (\d+) EEG settings.*?one family of (\d+) tests\): (\d+)\."
                  r" Better than the noise-input control after BH-FDR \(paired\): (\d+)", key_md)
    loso = re.search(r"Leave-subjects-out CV.*?: (\d+) of (\d+) pooled EEG-vs-noise tests significant", key_md)
    n_set, fam, n_chance, n_noise = m.groups()
    out = [f"- **Sentence retrieval:** {n_set} EEG settings were tested (10 representations x 2 heads x 2 pipelines "
           f"x 2 settings x 2 datasets). After Benjamini-Hochberg correction over one family of {fam} tests, "
           f"**{n_chance}** beat chance and **{n_noise}** beat the noise-input control."]
    if loso:
        out.append(f"- **Leave-subjects-out CV:** {loso.group(1)} of {loso.group(2)} pooled EEG-vs-noise tests "
                   "are significant with EEG better.")
    return "\n".join(out)


def best_rows(m):
    rows = []
    for ds, d in m[m.setting == "single trial"].groupby("dataset"):
        r = d.assign(gain=d.mrr - d.chance_mrr).sort_values("gain", ascending=False).iloc[0]
        rows.append({"dataset": ds, "representation": r.representation, "head": r["head"], "pipeline": r.pipeline,
                     "EEG MRR": f3(r.mrr), "chance": f3(r.chance_mrr), "noise input": f3(r["mrr_noise input"]),
                     "length-only": f3(r["mrr_length-only"]), "trial position": f3(r["mrr_trial position"]),
                     "p (vs chance)": f3(r.p_perm), "q (vs chance)": f3(r.q_global_vs_chance),
                     "p (vs noise)": f3(r.p_paired), "q (vs noise)": f3(r.q_global_vs_noise)})
    return pd.DataFrame(rows)


def per_rep(m):
    rows = []
    for (ds, rep), d in m.groupby(["dataset", "representation"], sort=False):
        rows.append({"dataset": ds, "representation": rep, "settings": len(d),
                     "best EEG MRR": f3(d.mrr.max()), "chance": f3(d.chance_mrr.iloc[0]),
                     "uncorrected p<0.05 vs chance": int((d.p_perm < 0.05).sum()),
                     "lowest q vs chance": f3(d.q_global_vs_chance.min()),
                     "lowest q vs noise": f3(d.q_global_vs_noise.min())})
    return pd.DataFrame(rows)


def random_vs_blocked(p):
    g = p.groupby(["dataset", "split", "setting", "representation"]).mrr.agg(["mean", "std"]).reset_index()
    g["MRR"] = g["mean"].map(f3) + " ± " + g["std"].map(f3)
    w = g.pivot_table(index=["dataset", "split", "setting"], columns="representation", values="MRR",
                      aggfunc="first").reset_index()
    ch = p.groupby("dataset").chance_mrr.first().map(f3)
    w.insert(3, "chance", w.dataset.map(ch))
    w.columns.name = None
    return w


def probes_subject(g):
    s = g[(g.level == "sentence") & (g.task == "subject ID") & (g.condition == "EEG")]
    w = s.pivot_table(index="representation", columns=["dataset", "pipeline"], values="score", aggfunc="first",
                      sort=False)
    w.columns = [f"{d} {p}" for d, p in w.columns]
    w = w.map(f3).reset_index()
    ch = s.groupby("dataset").chance.first()
    note = ", ".join(f"{d} {c:.3f}" for d, c in ch.items())
    return w, note


def probes_word(g):
    w = g[(g.level == "word") & (g.pipeline == "baseline")]
    keep = ["EEG", "Control: fixation measures only", "EEG + fixation measures", "Control: noise input"]
    w = w[w.condition.isin(keep)]
    t = w.pivot_table(index=["dataset", "task"], columns="condition", values="score", aggfunc="first",
                      sort=False)[keep]
    t = t.map(f3).reset_index()
    ch = w.groupby(["dataset", "task"]).chance.first().map(f3)
    t.insert(2, "chance", [ch[(d, k)] for d, k in zip(t.dataset, t.task)])
    t.columns.name = None
    return t


def build():
    key_md = (RES / "final_key_numbers_blocked.md").read_text()
    m = pd.read_csv(RES / "master_table_blocked.csv")
    g = pd.read_csv(RES / "p5g_summary_blocked.csv")
    p = pd.read_csv(RES / "p7d_random_vs_blocked.csv")
    subj, subj_chance = probes_subject(g)
    parts = [
        "### Headline",
        headline(key_md),
        "",
        "### Best single-trial setting per dataset",
        "Unseen subjects x unseen sentences, blocked split, ridge head (closed form, so one value per setting). "
        "This is the strongest row of each dataset, and it still does not survive correction.",
        "",
        table(best_rows(m)),
        "",
        "### Every representation (master table, 8 settings each per dataset)",
        "",
        table(per_rep(m)),
        "",
        "### Why the split is blocked: random vs blocked sentence split (MLP head, seeds 0-2, MRR mean ± sd)",
        "With a random 80/20 split, the trial-position control alone (no EEG at all) scores far above chance, "
        "because every subject reads the sentences in almost the same order. The blocked split removes that shortcut.",
        "",
        table(random_vs_blocked(p)),
        "",
        "### What the representations encode: subject-ID probe (balanced accuracy, EEG)",
        f"Chance: {subj_chance}. Subject identity dominates every representation; per-subject normalisation removes it.",
        "",
        table(subj),
        "",
        "### Word level: content vs function word, word length, word frequency (baseline pipeline)",
        "Balanced accuracy for content vs function word, R² for the other two. "
        "EEG has to add something on top of the eye-tracking measures to count.",
        "",
        table(probes_word(g)),
        "",
        "<details><summary>Generated key numbers (cell 15i, <code>results/final_key_numbers_blocked.md</code>)</summary>",
        "",
        key_md.strip(),
        "",
        "</details>",
    ]
    return "\n".join(parts)


def main():
    text = README.read_text()
    a, b = text.index(START) + len(START), text.index(END)
    README.write_text(text[:a] + "\n" + build() + "\n" + text[b:])
    print("README results section rebuilt from", RES)


if __name__ == "__main__":
    main()
