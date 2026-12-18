"""report/EEG_ZuCo_Report.docx: the written report, answering each point of the project brief.

    python report/build_report.py [--theme report/theme.yaml]

Every result number, table and generated chart comes from results/ through common.py, so a new run of the
notebook only needs a rebuild. Text edits belong in this file (a rebuild overwrites the .docx).
"""
from __future__ import annotations

import argparse
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

import common as C
from common import DATASETS, DS_NAME, REFERENCES, REPO_URL, Results, cite, f2, f3, pq

HERE = Path(__file__).resolve().parent
OUT = HERE / "EEG_ZuCo_Report.docx"
CHARTS = HERE / "figures"


class Report:
    def __init__(self, heading_colour: str):
        self.doc = Document()
        section = self.doc.sections[0]
        for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
            setattr(section, side, Inches(1))
        normal = self.doc.styles["Normal"]
        normal.font.name, normal.font.size = "Calibri", Pt(11)
        normal.paragraph_format.space_after = Pt(6)
        normal.paragraph_format.line_spacing = 1.1
        for level in (1, 2, 3):
            style = self.doc.styles[f"Heading {level}"]
            style.font.color.rgb = RGBColor.from_string(heading_colour.lstrip("#"))
        self.tables = self.figures = 0
        self._page_number(section)

    @staticmethod
    def _page_number(section) -> None:
        p = section.footer.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        field = OxmlElement("w:fldSimple")
        field.set(qn("w:instr"), "PAGE")
        p._p.append(field)

    def heading(self, text: str, level: int = 1) -> None:
        self.doc.add_heading(text, level)

    def text(self, *paragraphs: str) -> None:
        for paragraph in paragraphs:
            self.doc.add_paragraph(paragraph)

    def rich(self, parts: list[tuple[str, bool]]) -> None:
        """One paragraph of (text, bold) runs."""
        p = self.doc.add_paragraph()
        for text, bold in parts:
            p.add_run(text).bold = bold

    def bullets(self, items: list[str], style: str = "List Bullet") -> None:
        for item in items:
            self.doc.add_paragraph(item, style=style)

    def code(self, text: str) -> None:
        p = self.doc.add_paragraph()
        run = p.add_run(text)
        run.font.name, run.font.size = "Courier New", Pt(9)
        p.paragraph_format.line_spacing = 1.0

    def table(self, data, caption: str, size: float = 9, widths: list[float] | None = None) -> None:
        header, rows = data
        self.tables += 1
        p = self.doc.add_paragraph(f"Table {self.tables}. {caption}", style="Caption")
        p.paragraph_format.keep_with_next = True
        table = self.doc.add_table(rows=1, cols=len(header))
        table.style = "Light Grid Accent 1"
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = widths is None
        for i, values in enumerate([header, *rows]):
            cells = table.rows[0].cells if i == 0 else table.add_row().cells
            for j, (cell, value) in enumerate(zip(cells, values)):
                cell.text = str(value)
                if widths:
                    cell.width = Inches(widths[j])
                for run in cell.paragraphs[0].runs:
                    run.font.size = Pt(size)
                cell.paragraphs[0].paragraph_format.space_after = 0
        self.doc.add_paragraph()

    def figure(self, path: Path | None, caption: str, width: float = 6.3) -> None:
        self.figures += 1
        if path is None:
            self.doc.add_paragraph(C.missing("figure file"))
        else:
            self.doc.add_picture(str(path), width=Inches(width))
            self.doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            self.doc.paragraphs[-1].paragraph_format.keep_with_next = True
        self.doc.add_paragraph(f"Figure {self.figures}. {caption}", style="Caption")

    def page_break(self) -> None:
        self.doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


# ---------------------------------------------------------------------------------------------- sections

def title_page(r: Report, meta: dict, colour: str) -> None:
    def line(text, size=12, bold=False, italic=False, space=6, color=None):
        p = r.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(space)
        run = p.add_run("[to fill in]" if text is None else text)
        run.font.size, run.bold, run.italic = Pt(size), bold, italic
        if color:
            run.font.color.rgb = RGBColor.from_string(color.lstrip("#"))

    line("", space=60)
    line(meta.get("university", ""), 13, space=4)
    line(meta.get("department"), 12, space=40)
    line(meta.get("title"), 24, bold=True, space=10, color=colour)
    line(meta.get("subtitle"), 13, italic=True, space=40)
    line(f"{meta.get('course')}: {meta.get('project')}", 13, space=30)
    line(meta.get("student"), 14, bold=True, space=2)
    line(f"Student ID {meta.get('student_id')}", 12, space=30)
    line(f"Instructor: {meta.get('instructor')}", 12, space=4)
    line(meta.get("submission_date"), 12, space=4)
    line(REPO_URL, 10, space=4)
    r.page_break()


def abstract(r: Report, res: Results) -> None:
    h = res.headline()
    rs = res.run_settings()
    best = res.best_rows().set_index("dataset")
    lo, hi = res.subject_range("baseline")
    nlo, nhi = res.subject_range("subject-normalized")
    w1 = {k: res.word_value("zuco1", "content vs function word", k)
          for k in ("EEG", "Control: fixation measures only")}
    r.heading("Abstract")
    r.text(
        "Can EEG recorded while people read tell us which sentence they were reading, for readers the model "
        "has never seen? This project tests that question on ZuCo 1.0 and ZuCo 2.0 "
        f"{cite('Hollenstein2018', 'Hollenstein2020')} with a hand-crafted band-power baseline, three frozen "
        "EEG foundation models (CBraMod, LaBraM, EEGPT), one model fine-tuned on ZuCo with self-supervision, "
        "word-level EEG aligned to eye fixations, and Euclidean Alignment variants. Decoding is framed as "
        "retrieval: the EEG of one sentence is mapped into a sentence-embedding space and all test sentences "
        "are ranked. Test sentences are held out in contiguous blocks and test readers are held out entirely, "
        "and every result runs next to controls that contain no brain signal.",
        f"None of the {h['settings']} EEG settings decodes the sentence above chance after Benjamini-Hochberg "
        f"correction over one family of {h['family']} tests ({h['q_chance']} significant; smallest q "
        f"{f3(h['min_q_chance'])}), and none beats the noise-input control ({h['q_noise']}). Before correction "
        f"{h['p_uncorrected']} settings reach p < 0.05, against about {h['expected_by_chance']:.0f} expected by "
        f"chance alone. The best single setting (ZuCo 1.0, frozen CBraMod) reaches MRR "
        f"{f3(best.loc['zuco1', 'mrr'])} against a chance level of {f3(best.loc['zuco1', 'chance_mrr'])}, but a "
        f"model that sees only sentence length reaches {f3(best.loc['zuco1', 'mrr_length-only'])}. "
        f"Leave-subjects-out cross-validation gives {res.loso()['significant']} of {res.loso()['tests']} "
        "significant EEG-over-noise results.",
        "The controls also explain why more positive numbers appear with a random sentence split: the "
        f"position of a trial in the session alone reaches MRR {f3(res.position_shortcut('zuco1', 'random'))} "
        "on unseen ZuCo 1.0 readers. What the representations encode very strongly is who is reading: a "
        f"linear probe identifies the subject with balanced accuracy {f3(lo)} to {f3(hi)}, which falls to "
        f"{f3(nlo)} to {f3(nhi)} after per-subject normalisation. At the word level, eye-tracking measures "
        f"separate content from function words ({f3(w1['Control: fixation measures only'])} balanced accuracy "
        f"on ZuCo 1.0) while EEG stays near chance ({f3(w1['EEG'])}).",
        "The result is a careful negative one: with this data size, a 2-second window and strict controls, "
        "the EEG representations tested here carry no measurable sentence identity that transfers to new "
        f"readers. The run used RUN_FAST = {rs.get('run_fast', '?')} with seeds {rs.get('seeds', '?')} and "
        "a small fixed test set; Section 8 lists what this does and does not rule out.")
    r.page_break()


def introduction(r: Report) -> None:
    r.heading("1. Introduction and research questions")
    r.text(
        "Reading a sentence leaves a trace in the EEG, and public datasets such as ZuCo record EEG and eye "
        "tracking together while people read natural sentences. Several papers report EEG-to-text decoding on "
        f"ZuCo {cite('WangJi2022')}. Jo et al. {cite('Jo2024')} later showed that some of those models produce "
        "similar text when the input is noise, because the language model behind them learns the training "
        "sentences rather than the EEG. A decoder can only be trusted if it beats controls that hold no "
        "brain signal.",
        "The project brief asks for six things. The report answers each in turn, and Section 7 collects the "
        "answers in one table:")
    r.bullets([
        "Preprocess ZuCo EEG into a form the models can use, with checks that the signal is real.",
        "Build at least two EEG representations, including one fine-tuned on ZuCo with self-supervised "
        "learning, and compare them with baselines.",
        "Decode the sentence being read from EEG, and show that the decoder beats a noise-input control.",
        "Measure how the representations hold up when signal quality drops.",
        "Test generalisation to unseen subjects and across the two datasets.",
        "Give a final analysis of what the EEG representations do and do not capture."], "List Number")
    r.text(
        "The question this report answers is narrow on purpose: can a model trained on some readers "
        "identify which of the unseen test sentences a new reader is reading, better than chance and "
        "better than every non-brain control, after correcting for the number of tests?")


def related_work(r: Report) -> None:
    r.heading("2. Background and related work")
    r.text(
        f"ZuCo 1.0 {cite('Hollenstein2018')} and ZuCo 2.0 {cite('Hollenstein2020')} record 128-channel EEG "
        "(105 scalp channels after the authors' cleaning) and eye tracking while subjects read movie reviews "
        "and Wikipedia sentences. Each sentence is read once per subject, and every subject reads the "
        "sentences in nearly the same order. That fixed order matters later: anything that drifts over a "
        "session (electrode impedance, fatigue, attention) becomes a clue to the position of a sentence, "
        "and so to its identity, without any language content.",
        f"Open-vocabulary EEG-to-text models {cite('WangJi2022')} feed EEG features into a pretrained "
        f"sequence-to-sequence language model. Jo et al. {cite('Jo2024')} showed that teacher forcing during "
        "evaluation and the absence of a noise baseline inflate those results. This project therefore uses "
        "retrieval instead of free generation: the score depends only on how close the EEG prediction lands "
        "to the right sentence among all test sentences, and the same pipeline can be run on noise.",
        f"EEG foundation models are pretrained on thousands of hours of clinical EEG. CBraMod "
        f"{cite('Wang2025')} uses criss-cross spatial and temporal attention over patches, LaBraM "
        f"{cite('Jiang2024')} learns a neural codebook with masked modelling, and EEGPT {cite('Wang2024')} "
        "uses masked autoencoding with spatio-temporal alignment. Euclidean Alignment "
        f"{cite('HeWu2020')} whitens each subject's trials with that subject's own mean covariance, a "
        "label-free way to reduce differences between people. Sentence targets come from Sentence-BERT "
        f"{cite('Reimers2019')} with the MiniLM encoder {cite('WangMiniLM2020')}; the MLP head is trained with "
        f"a CLIP-style contrastive loss {cite('Radford2021')}, and ridge predictions are also scored with CSLS "
        f"{cite('Conneau2018')}, which down-weights candidates that are close to every query.")


def data_section(r: Report, res: Results) -> None:
    nb = res.nb
    r.heading("3. Data and preprocessing")
    r.heading("3.1 Data", 2)
    rows = []
    for ds in DATASETS:
        tr = nb.trials(ds)
        sp = nb.split_subjects(ds) or {}
        bl = nb.blocked(ds) or {}
        rows.append([DS_NAME[ds], nb.subjects(ds), tr[0] if tr else "n/a", tr[1] if tr else "n/a",
                     ", ".join(sp.get("test", [])), ", ".join(sp.get("val", [])), len(sp.get("train", [])),
                     f"{bl.get('train', 'n/a')} / {bl.get('test', 'n/a')}"])
    r.text(
        "Both datasets were downloaded from OSF, Normal Reading task only, for every available subject. "
        "The notebook keeps a trial when at least 2 s of EEG are available and the omission rate (the share "
        f"of missing samples) is below 0.90. Table {r.tables + 1} gives the result and the split; Appendix A "
        "lists the trials kept per subject.")
    r.table((["Dataset", "Subjects", "Trials kept", "Sentences", "Test subjects", "Validation",
              "Train subjects", "Train / test sentences"], rows),
            "Data after filtering and the subject and sentence split (from the notebook's printed output).")
    bl = nb.blocked("zuco1") or {}
    r.text(
        f"Sentences are split in contiguous blocks, not at random. In ZuCo 1.0 the {bl.get('test', '?')} "
        f"test sentences form {bl.get('blocks', '?')} blocks of {bl.get('block_size', '?')}, and "
        f"{bl.get('buffer', '?')} buffer sentences around the blocks are dropped, so the closest training "
        f"sentence is {bl.get('closest', '?')} positions away from any test sentence. Test subjects are "
        "never seen during training, so every headline number is for an unseen reader reading an unseen "
        "sentence. Section 6.2 shows why the blocked split is needed.")
    r.heading("3.2 Preprocessing", 2)
    r.bullets([
        "Missing samples (NaN) are interpolated per channel.",
        "Band-pass 0.5-45 Hz (IIR) and a 50 Hz notch, then resampling from 500 Hz to 200 Hz.",
        "The first 2 s after sentence onset are kept, so every trial has the same length.",
        "Each trial is z-scored per channel with the median and inter-quartile range and clipped at ±15.",
        "The 105-channel EGI montage is mapped to 19 standard 10-20 positions for the foundation models, "
        "which were pretrained on 10-20 data; band-power features use all 105 channels.",
        "Six signal-quality measures are stored per trial for the robustness analysis."])
    r.text(
        "Two checks confirm that the data behave like real EEG before any model is trained. Reading time "
        f"grows with sentence length (Figure {r.figures + 1}), and the correlation between two channels falls as the "
        f"distance between the electrodes grows (Figure {r.figures + 2}), as volume conduction predicts.")
    r.figure(C.notebook_figure("p1_duration_sanity_check.png"),
             "Reading time against sentence length for one subject of each dataset (notebook check P1).", 6.0)
    r.figure(C.notebook_figure("p2_channel_check.png"),
             "Correlation between channel pairs against the 3-D distance between their electrodes (P2).", 4.6)
    r.figure(C.notebook_figure("p2_preproc_example.png"),
             "One channel of one trial before and after preprocessing (P2).", 6.0)


REPS = [
    ("A", "Band-power", "Log power in 5 frequency bands on each of the 105 channels.",
     "Hand-crafted baseline"),
    ("B", "Frozen CBraMod", "Encoder output of the pretrained model on the 19 channels, averaged over "
     "patches.", f"Foundation model {cite('Wang2025')}"),
    ("C", "SSL-fine-tuned CBraMod", "CBraMod fine-tuned on ZuCo with masked-patch reconstruction "
     "(train subjects of both datasets).", "Self-supervised on ZuCo"),
    ("D", "Word-level fixation EEG", "ZuCo's own band power during the fixations on the first 8 words "
     "(8 bands × 105 channels).", "Eye-tracking aligned"),
    ("E", "Frozen LaBraM", "Pretrained LaBraM encoder on the 19 channels.", f"Foundation model "
     f"{cite('Jiang2024')}"),
    ("F", "Frozen EEGPT", "Pretrained EEGPT encoder; 2 s resampled to 256 Hz.", f"Foundation model "
     f"{cite('Wang2024')}"),
    ("+EA", "Euclidean Alignment", "Each subject's trials whitened with that subject's mean covariance "
     "before the encoder (A, B, E and F).", f"Label-free alignment {cite('HeWu2020')}"),
]


def representations(r: Report, res: Results) -> None:
    rs = res.run_settings()
    r.heading("4. EEG representations")
    r.text(
        f"The brief asks for at least two representations, one of them fine-tuned on ZuCo with "
        f"self-supervision. The project builds {res.headline()['representations']} (Table {r.tables + 1}): six "
        "base "
        "representations and four Euclidean Alignment variants.")
    r.table((["", "Representation", "What it is", "Kind"], [list(x) for x in REPS]),
            "The representations compared.", 9, [0.5, 1.5, 3.3, 1.4])
    r.text(
        "Representation C is the self-supervised one. Half of the 1-second patches of each training trial "
        f"are masked and the model learns to reconstruct them (Figure {r.figures + 1}); the encoder output is then used in "
        "the same way as B. The validation loss is measured on the validation subjects. "
        f"With RUN_FAST = {rs.get('run_fast', '?')} the fine-tuning ran for the shorter schedule (8 epochs "
        "instead of 15). C is version 1: its training trials included train subjects reading the test "
        "sentences (EEG only, never the text). Test subjects were never used, but the rule that test "
        "sentences never touch training is not strictly kept for C; Section 8 discusses this.")
    r.figure(C.notebook_figure("p4_ssl_loss_curve.png"),
             "Masked-patch reconstruction loss during self-supervised fine-tuning of CBraMod (P4).", 4.6)


def method(r: Report, res: Results) -> None:
    h = res.headline()
    r.heading("5. Decoding task, controls and statistics")
    r.figure(C.pipeline_figure(CHARTS / "pipeline.png"),
             "Decoding pipeline. Every control goes through exactly the same steps as the EEG.", 6.5)
    r.heading("5.1 Sentence retrieval", 2)
    r.text(
        "Each sentence is embedded once with all-MiniLM-L6-v2 (384 dimensions). A head maps an EEG "
        "representation to that space, trained only on train subjects reading train sentences. At test "
        "time the prediction for one trial is compared with every test sentence of the dataset, and the "
        "rank of the correct one gives the mean reciprocal rank (MRR) and top-k accuracy. 2-vs-2 accuracy "
        "asks whether the prediction is closer to the right sentence than to a random other one.",
        "Two kinds of head are used. The MLP head (256 hidden units, 30 epochs, seeds 0, 1 and 2) is trained "
        "with a CLIP-style contrastive loss. The ridge head maps features linearly to the embedding and "
        "is scored with cosine similarity or with CSLS. Each head runs on raw features (baseline) and on "
        "features normalised per subject without labels (subject-normalized), on single trials and on "
        f"trials averaged over unseen readers. Over {h['datasets']} datasets, {h['representations']} "
        f"representations, {h['heads']} ridge scoring rules, {h['pipelines']} pipelines and "
        f"{h['setting_kinds']} settings this gives the {h['settings']} settings of the master table.")
    r.heading("5.2 Controls", 2)
    r.bullets([
        "Noise input: Gaussian noise of the same shape as the EEG goes through the same pipeline and head.",
        "Shuffled pairs: the head is trained with EEG and sentences mismatched.",
        "Length only: the only feature is the number of words in the sentence.",
        "Trial position only: the only feature is where the trial sits in the session.",
        "Word level: eye-tracking (fixation) measures alone, without EEG."])
    r.heading("5.3 Statistics", 2)
    r.text(
        "Each EEG result is tested against chance with a label-permutation test (1000 permutations for "
        "the ridge heads) and against the noise control with a paired sign-flip test over sentences. All "
        f"p-values of the retrieval study form one family of {h['family']} tests, corrected with the "
        f"Benjamini-Hochberg false discovery rate {cite('BH1995')}. A result counts only if q < 0.05 and "
        "EEG is above the control. Linear probes (Section 6.3) use the same correction within their own "
        "family.")


def results_section(r: Report, res: Results) -> None:
    h = res.headline()
    rs = res.run_settings()
    r.heading("6. Results")

    # 6.1 headline
    r.heading("6.1 Sentence decoding on unseen readers", 2)
    best = res.best_rows().set_index("dataset")
    r.text(
        f"Across all {h['settings']} settings, {h['q_chance']} beat chance after correction and "
        f"{h['q_noise']} beat the noise-input control. The smallest q-value is {f3(h['min_q_chance'])}. "
        f"Before correction {h['p_uncorrected']} settings reach p < 0.05, close to the "
        f"{h['expected_by_chance']:.0f} expected when nothing is there, and the p-values spread evenly from "
        f"0 to 1 (Figure {r.figures + 1}), which is what no effect looks like.",
        f"Table {r.tables + 1} shows the best setting in each dataset. In ZuCo 1.0, frozen CBraMod with a ridge head "
        f"reaches MRR {f3(best.loc['zuco1', 'mrr'])} against chance {f3(best.loc['zuco1', 'chance_mrr'])} "
        f"and noise {f3(best.loc['zuco1', 'mrr_noise input'])}, but sentence length alone gets "
        f"{f3(best.loc['zuco1', 'mrr_length-only'])}. The best ZuCo 2.0 setting "
        f"({best.loc['zuco2', 'representation']}) reaches {f3(best.loc['zuco2', 'mrr'])} against chance "
        f"{f3(best.loc['zuco2', 'chance_mrr'])} and noise {f3(best.loc['zuco2', 'mrr_noise input'])}. Picking the "
        "best of many settings after the fact always finds something; the correction is what stops this "
        "from being read as a finding.")
    r.figure(C.headline_figure(res, CHARTS / "headline.png"),
             f"Left: permutation p-values of the {h['settings']} retrieval settings; the dashed line is the "
             "count expected if EEG carried no sentence information. Right: the same settings after "
             "BH-FDR correction, sorted.")
    r.table(res.best_table(), "Best retrieval setting per dataset (single trial, unseen subjects × unseen "
            "sentences) and every control.", 8)
    r.figure(C.notebook_figure("p8_main_results_blocked.png"),
             "MLP head, unseen subjects × unseen sentences: EEG against its controls (notebook figure P8).",
             6.3)
    p5e = res.p5[res.p5.condition == "EEG"]
    l1, l2 = res.length_only_mlp("zuco1"), res.length_only_mlp("zuco2")
    above = all(l > p5e[p5e.dataset == ds].mrr.max() for ds, l in (("zuco1", l1), ("zuco2", l2)))
    r.text(f"The MLP head gives the same picture (Table {r.tables + 1}): the smallest median p-value "
           f"against chance is {pq(p5e.p_perm_median.min())}, and sentence length alone scores {f3(l1)} in "
           f"ZuCo 1.0 and {f3(l2)} in ZuCo 2.0"
           + (", higher than any EEG representation with this head." if above else "."))
    r.table(res.p5_table(), "MLP head (mean ± sd over seeds), single trial, unseen subjects.", 9)

    # 6.3 shortcuts
    r.heading("6.2 Why a random split looks better: session order", 2)
    pr = res.probe_best("session position")
    r.text(
        "With a random sentence split, test sentences sit between training sentences recorded minutes "
        "earlier and later. Slow drifts in the recording then identify the neighbourhood of a sentence. "
        "The trial-position control, which contains no EEG at all, shows the size of this shortcut "
        f"(Table {r.tables + 1}, Figure {r.figures + 1}): on unseen ZuCo 1.0 readers it reaches MRR "
        f"{f3(res.position_shortcut('zuco1', 'random'))} with a random split and "
        f"{f3(res.position_shortcut('zuco1', 'blocked'))} with the blocked split; in ZuCo 2.0 the numbers are "
        f"{f3(res.position_shortcut('zuco2', 'random'))} and {f3(res.position_shortcut('zuco2', 'blocked'))}. "
        "The blocked split takes most of this away, which is why it is the headline protocol.",
        "The EEG itself carries this drift. A linear probe predicts the position of a sentence in the "
        f"session from EEG with R² up to {f3(pr['eeg'].score)} ({pr['eeg'].representation}, "
        f"{DS_NAME[pr['eeg'].dataset]}, q {pq(pr['eeg'].q_bh)}), significant in {pr['n_sig']} of "
        f"{pr['n_eeg']} probes; sentence length alone reaches {f3(pr['length'])} on the "
        "same probe. A decoder that looks successful on a random split may be reading the clock, "
        "not the sentence.")
    r.table(res.random_blocked_table(), "Random against blocked sentence split, MLP head (mean ± sd over "
            "seeds). The last column uses trial position only, no EEG.", 8)
    r.figure(C.shortcut_figure(res, CHARTS / "shortcut.png"),
             "Unseen subjects: random split (light) against blocked split (dark). Trial position alone "
             "beats every EEG representation on the random split.")

    # 6.4 probes
    r.heading("6.3 What the representations encode: who is reading", 2)
    lo, hi = res.subject_range("baseline")
    nlo, nhi = res.subject_range("subject-normalized")
    pl = res.probe_best("sentence length (words)")
    r.text(
        "Linear probes ask what information a representation holds without training a decoder. The "
        f"strongest signal by far is the identity of the reader (Table {r.tables + 1}, Figure {r.figures + 1}). A logistic probe on "
        "held-out trials of the training subjects identifies the subject with balanced accuracy "
        f"{f3(lo)} to {f3(hi)}, against chance {f3(res.subject_chance('zuco1'))} (ZuCo 1.0) and "
        f"{f3(res.subject_chance('zuco2'))} (ZuCo 2.0). Per-subject normalisation removes almost all of it "
        f"({f3(nlo)} to {f3(nhi)}), yet sentence decoding does not improve after normalisation either, so "
        "subject identity is not hiding a sentence signal underneath.",
        "Properties of the sentence are not visible to the probes on unseen readers. Sentence length is "
        f"predicted with R² of at most {f3(pl['eeg'].score)} from EEG ({pl['n_sig']} of {pl['n_eeg']} probes "
        f"significant), while the length-only control reaches {f3(pl['length'])} by construction "
        f"(Table {r.tables + 2}).")
    r.table(res.subject_table(), "Subject-ID probe, balanced accuracy, raw and per-subject normalised "
            "features.", 9)
    r.figure(C.subject_figure(res, CHARTS / "subject.png"),
             "Subject identity is decodable from every representation until per-subject normalisation.")
    r.table(res.sentence_probe_table(), "Sentence-level probes on unseen subjects (R²), best EEG "
            "representation against the non-EEG controls.", 8)

    # word level
    r.heading("6.4 Word level: eye tracking carries the signal", 2)
    w = {k: res.word_value("zuco1", "content vs function word", k)
         for k in ("EEG", "Control: fixation measures only", "EEG + fixation measures")}
    r.text(
        "At the word level ZuCo provides EEG band power during each fixation. Three probes ask whether a "
        f"word is a content or a function word, how long it is and how frequent it is (Table {r.tables + 1}, "
        f"Figure {r.figures + 1}). "
        f"In ZuCo 1.0, eye-tracking measures alone separate content from function words with balanced "
        f"accuracy {f3(w['Control: fixation measures only'])}, EEG alone gets {f3(w['EEG'])}, and adding EEG "
        f"to the eye-tracking measures gives {f3(w['EEG + fixation measures'])}. For word length and word "
        "frequency the EEG R² is at or below zero while fixation measures explain part of the variance. "
        "Readers look at long and rare words longer; the EEG adds little on top of that.")
    r.table(res.word_table(), "Word-level probes on unseen subjects.", 8)
    r.figure(C.word_figure(res, CHARTS / "word.png"), "Word-level probes: EEG, eye tracking, both, and "
             "noise. The dashed line is chance.")

    # SSL
    r.heading("6.5 Self-supervised fine-tuning (C) against the frozen model (B)", 2)
    r.text(
        f"The brief asks whether fine-tuning on ZuCo with self-supervision helps. Table {r.tables + 1} compares C with the "
        "frozen model B on every measure that has both. Neither B nor C decodes the sentence above "
        "chance, so there is no decoding gain for fine-tuning to show, and fine-tuning makes the "
        "representation less robust: under added noise and missing channels C keeps less "
        "information than B. Masked reconstruction on ZuCo appears to tune the encoder to "
        "this recording setup rather than to language, although the shortened schedule leaves this open.")
    r.table(res.ssl_rows(), "Frozen CBraMod (B) against SSL-fine-tuned CBraMod (C).", 9)

    # EA
    ea = res.ea()
    r.heading("6.6 Euclidean Alignment", 2)
    drops = ", ".join(f"{a} {DS_NAME[ds]} {f3(x)} → {f3(y)}" for a, ds, x, y in ea["subject"])
    r.text(
        f"Euclidean Alignment raised MRR in {ea['better']} of {ea['pairs']} matched comparisons with the "
        f"unaligned representation, but {ea['significant']} of the aligned settings are significant after "
        "correction. It does what it is meant to do on subject identity: subject-ID accuracy falls for "
        + ("every" if all(y < x for _, _, x, y in ea["subject"]) else "most")
        + f" representation ({drops}). Removing the reader does not reveal the sentence.")
    r.figure(C.notebook_figure("p8_ea_effect_blocked.png"),
             "Each representation with (square) and without (circle) Euclidean Alignment: subject-ID "
             "accuracy against unseen-subject MRR (notebook figure P8).", 6.0)

    # robustness
    r.heading("6.7 Robustness to signal quality", 2)
    nq = res.natural_quality()
    dlo, dhi = res.decoding_under_damage()
    hz = {ds: {hd: res.p6b_value(ds, "A", hd, "noise", "0") for hd in ("standard", "quality")}
          for ds in DATASETS}
    r.text(
        "Two kinds of signal-quality loss are tested. Natural quality uses the six quality measures stored "
        f"per trial: across {nq['tests']} correlations between trial quality and retrieval rank, "
        f"{nq['p05']} reach p < 0.05 (about {nq['expected']:.1f} expected by chance; largest |ρ| "
        f"{f2(nq['max_abs_rho'])}). Synthetic damage adds Gaussian noise from 20 to -5 dB SNR or drops 10 to "
        "50 % of channels.",
        "Because sentence decoding is at chance even on clean data, it cannot get worse in a meaningful "
        f"way: retrieval MRR stays between {f3(dlo)} and {f3(dhi)} across every degradation, representation "
        "and head. Robustness is therefore measured on what the representations do hold, the identity of "
        f"the reader (Table {r.tables + 1}, Figure {r.figures + 1}). Band-power holds subject identity best on clean "
        "data and at 10 dB, then collapses: at 0 dB its subject-ID accuracy drops to "
        f"{f3(hz['zuco1']['standard'])} (ZuCo 1.0) and {f3(hz['zuco2']['standard'])} (ZuCo 2.0). A head that "
        "also sees the quality measures recovers it to "
        f"{f3(hz['zuco1']['quality'])} and {f3(hz['zuco2']['quality'])} (Table {r.tables + 2}). The frozen foundation "
        "model B holds up best when channels are missing, and the SSL-fine-tuned C keeps less than B "
        "under every kind of damage.")
    r.table(res.robustness_table(), "Subject-ID accuracy under damage, standard head "
            f"(chance {f3(res.p6b_chance('zuco1'))} / {f3(res.p6b_chance('zuco2'))}).", 9)
    r.table(res.heads_table("0"), "Subject-ID accuracy at 0 dB SNR by head: standard, trained with noise "
            "augmentation, and quality-aware.", 9)
    r.figure(C.robustness_figure(res, CHARTS / "robustness.png"),
             "Subject-ID accuracy as noise rises, by representation (colour) and head (line style).")
    r.figure(C.notebook_figure("p6_robustness_curves_blocked.png"),
             "Sentence retrieval under noise and channel dropout stays at chance (notebook P6).",
             6.3)

    # generalisation
    r.heading("6.8 Generalisation: seen and unseen readers, all subjects, other dataset", 2)
    lo_ = res.loso()
    top = lo_["top"]
    best_c, other_c, ctrl = res.cross_best()
    r.text(
        f"Seen against unseen subjects (Table {r.tables + 1}). Training and testing on the same people, on new "
        "sentences, does not give a reliable sentence signal either, so the gap is not only a "
        "between-people problem.",
        f"Leave-subjects-out cross-validation (Table {r.tables + 2}). With only {sum(rs.get('test_subjects', {}).values())} "
        f"fixed test subjects, one unlucky choice could hide or fake an effect. The ridge heads were "
        f"therefore re-run with {lo_['folds']}-fold cross-validation over subjects, so every subject is "
        f"tested once. {lo_['significant']} of {lo_['tests']} EEG-over-noise tests are significant after "
        f"correction ({lo_['uncorrected']} before correction). The largest difference is "
        f"{top.representation} in {DS_NAME[top.dataset]}: MRR {f3(top.mrr_eeg)} against noise "
        f"{f3(top.mrr_noise)} over {int(top.n_queries)} queries (p {pq(top.p_paired)}).",
        f"Cross-dataset transfer (Table {r.tables + 3}). Band-power trained on one dataset and tested on the other is "
        f"the one place where EEG sits above its controls: {DS_NAME[best_c.train]} → {DS_NAME[best_c.test]} "
        f"reaches MRR {f3(best_c.mrr)} (median p {pq(best_c.p)}), against "
        + ", ".join(f"{f3(x.mrr)} for {x.features.replace('Control: ', '')}" for _, x in ctrl.iterrows())
        + f". The other direction gives {f3(other_c.mrr)} (median p {pq(other_c.p)}). These p-values are "
        "uncorrected, the effect appears in one direction only, and the within-dataset band-power result "
        "is at chance, so this is a lead for a larger study rather than a finding.")
    r.table(res.seen_unseen_table(), "Seen against unseen subjects, MLP head (median over seeds).", 9)
    r.table(res.loso_table(), f"Leave-subjects-out CV ({lo_['folds']} folds), best ridge setting per "
            "representation (mean ± sd over folds).", 8)
    r.table(res.cross_table(), "Cross-dataset transfer with band-power and its controls (mean ± sd over "
            "seeds).", 8)
    r.figure(C.generalisation_figure(res, CHARTS / "generalisation.png"),
             "Left: leave-subjects-out EEG MRR against the matching noise control; points on the dashed "
             "line mean EEG equals noise. Right: cross-dataset band-power against its controls.")


def discussion(r: Report, res: Results) -> None:
    h = res.headline()
    lo, hi = res.subject_range("baseline")
    r.heading("7. Discussion: answers to the brief")
    rows = [
        ["1. Preprocessing", "Filtering, resampling, a fixed 2 s window, robust scaling, 105 → 19 channel "
         "mapping. Reading time and channel-distance checks behave like real EEG.", "3, Fig. 1-3"],
        ["2. Representations incl. SSL", f"{h['representations']} representations: band-power, three frozen "
         "foundation models, SSL-fine-tuned CBraMod, word-level EEG, and EA variants. SSL fine-tuning "
         "did not help and reduced robustness.", "4, 6.5"],
        ["3. Decoding vs noise control", f"0 of {h['settings']} settings beat chance or the noise control "
         f"after BH-FDR over {h['family']} tests; sentence length alone often scores higher.", "6.1"],
        ["4. Signal-quality robustness", "Decoding is at chance clean and damaged. On subject identity, "
         "band-power collapses at 0 dB unless the head sees quality measures; frozen CBraMod holds up "
         "best under channel dropout; SSL-tuned C keeps less than B.", "6.7"],
        ["5. Unseen subjects, cross-dataset", f"Unseen subjects at chance; leave-subjects-out "
         f"{res.loso()['significant']} of {res.loso()['tests']}; one uncorrected cross-dataset lead.",
         "6.8"],
        ["6. Final analysis", f"Representations encode the reader (subject ID {f3(lo)}-{f3(hi)}) and session "
         "drift, not the sentence; eye tracking carries the word-level signal.", "6.2-6.4, 7"],
    ]
    r.table((["Brief requirement", "Answer", "Section"], rows), "Each requirement of the brief and where "
            "the report answers it.", 9, [1.6, 4.0, 0.9])
    r.text(
        "Why is a negative result worth reporting? Because the easy version of this project produces a "
        "positive one. With a random sentence split and no controls, several representations here would "
        "appear to decode sentences well above chance. The controls show where that apparent signal comes "
        "from: sentence length, the order of the session, and the identity of the reader. Each of these is "
        "a real property of the recordings, but none of them is the brain reading a sentence.",
        "What the evidence supports is specific. The EEG representations tested here, with a 2-second "
        "window and the amount of ZuCo data available per sentence, carry strong information about who "
        "is reading and when in the session, and no measurable information about which sentence is being "
        "read that transfers to a new reader. It does not show that EEG holds no language information at "
        "all: averaging many repetitions, word-locked analysis with longer windows, or far more data could "
        "change the picture. It does show that claims of sentence decoding on ZuCo need these controls "
        f"before they can be believed, in line with Jo et al. {cite('Jo2024')}.")


def limitations(r: Report, res: Results) -> None:
    rs = res.run_settings()
    ts = rs.get("test_subjects", {})
    r.heading("8. Limitations")
    r.bullets([
        "Representation C is version 1: its self-supervised fine-tuning saw EEG of the training subjects "
        "reading the test sentences (no text, no test subjects). This could only make C look better, and C "
        "still does not decode, so the conclusion stands, but a clean version 2 should be trained on train "
        "sentences only.",
        f"Only {ts.get('zuco1', '?')} test subjects in ZuCo 1.0 and {ts.get('zuco2', '?')} in ZuCo 2.0 are "
        "fixed. The leave-subjects-out cross-validation covers every subject for the ridge heads, but not for "
        "the MLP head.",
        f"The run used RUN_FAST = {rs.get('run_fast', '?')}: fewer SSL epochs and seeds {rs.get('seeds', '?')}. "
        "A full run could change individual numbers, though not plausibly from 0 to a corrected effect.",
        "Only the first 2 s of each sentence are used, which covers the first few words of a typical "
        "sentence; longer sentences are only partly represented.",
        "The foundation models receive robust z-scored input, while they were pretrained on differently "
        "scaled signals; the input scale was not tuned.",
        "LaBraM (E) and EEGPT (F) were added after the robustness study, which covers A, B and C only.",
        "Retrieval over all test sentences is a demanding task; a coarser task (for example sentiment, or "
        "Wikipedia against movie review) might show an effect that sentence identity does not."])


def conclusion(r: Report, res: Results) -> None:
    h = res.headline()
    r.heading("9. Conclusion")
    r.text(
        "This project built a complete, controlled pipeline for decoding sentences from ZuCo EEG: careful "
        f"preprocessing, {h['representations']} representations including a self-supervised one, two "
        "kinds of decoding head, five non-brain controls, held-out readers and sentence blocks, "
        "leave-subjects-out cross-validation, robustness tests and cross-dataset transfer, with every test "
        "corrected for multiple comparisons. Under those conditions EEG does not identify the sentence for "
        "a new reader. The signal the models find is the reader and the session, and at the word level the "
        "eyes say more than the EEG. The most useful outcome is the protocol itself: any future claim of "
        "EEG-to-text decoding on ZuCo can be run through the same controls in this repository.")


def references(r: Report) -> None:
    r.heading("References")
    for i, (_, ref) in enumerate(REFERENCES, 1):
        p = r.doc.add_paragraph(f"[{i}] {ref}")
        p.paragraph_format.left_indent = Inches(0.35)
        p.paragraph_format.first_line_indent = Inches(-0.35)


def appendix(r: Report, res: Results) -> None:
    r.page_break()
    r.heading("Appendix A. Further tables and figures")
    om = res.nb.omission_table()
    if om is not None:
        rows = [[DS_NAME[x.dataset], x.subject, x.total, x.valid, x.low_omission, x.kept]
                for x in om.itertuples()]
        r.table((["Dataset", "Subject", "Sentences", "Valid", "Omission < 0.90", "Kept (≥ 2 s)"], rows),
                "Trials per subject at each filtering step (notebook cell 10).", 8)
    r.table(res.per_rep_table(), "Retrieval by representation over its 8 settings per dataset: best MRR, "
            "settings with uncorrected p < 0.05, and smallest q.", 8)
    r.figure(C.notebook_figure("p2_channel_map.png"), "The 19 EGI electrodes used as 10-20 positions.", 4.2)
    r.figure(C.notebook_figure("p8_example_trial_zuco1_ZKH.png"),
             "One preprocessed test trial (19 channels, 2 s) from a ZuCo 1.0 test subject.", 6.0)
    r.figure(C.notebook_figure("p8_forest_heads_blocked.png"),
             "MRR minus chance for every head and pipeline, with the noise control (notebook P8).", 6.3)
    r.figure(C.notebook_figure("p8_probe_heatmap_baseline_blocked.png"),
             "All linear probes, raw features (notebook P8).", 6.3)
    r.heading("Appendix B. Reproducing the results and this report")
    r.text("The notebook eeg_project_final_v2.ipynb runs on Google Colab and writes every CSV and figure "
           "into results/. The report and the slides are then rebuilt from those files:")
    r.code("pip install python-docx python-pptx pandas pyyaml matplotlib\n"
           "python report/build_report.py\n"
           "python report/build_slides.py")
    r.text(f"Code and results: {REPO_URL}")


def build(theme_path: Path) -> Path:
    theme = C.load_yaml(theme_path)
    C.use_theme(theme)
    CHARTS.mkdir(exist_ok=True)
    meta = C.load_yaml(HERE / "meta.yaml")
    res = Results()
    r = Report(theme["colours"]["title"])
    title_page(r, meta, theme["colours"]["title"])
    abstract(r, res)
    introduction(r)
    related_work(r)
    data_section(r, res)
    representations(r, res)
    method(r, res)
    results_section(r, res)
    discussion(r, res)
    limitations(r, res)
    conclusion(r, res)
    references(r)
    appendix(r, res)
    props = r.doc.core_properties
    props.author = props.last_modified_by = meta.get("student") or ""
    props.title = meta.get("title") or ""
    props.comments = ""
    r.doc.save(OUT)
    return OUT


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--theme", type=Path, default=HERE / "theme.yaml")
    print("wrote", build(ap.parse_args().theme))
