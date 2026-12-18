"""report/EEG_ZuCo_Slides.pptx: the discussion deck, 16:9, with speaker notes.

    python report/build_slides.py [--theme report/theme.yaml]

Colours, fonts and decorations come from the theme file, numbers from results/ (through common.py), so a
new theme or a new run only needs a rebuild. Slide text edits belong in this file.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

import common as C
from common import DATASETS, DS_NAME, REPO_URL, Results, f3, pq

HERE = Path(__file__).resolve().parent
OUT = HERE / "EEG_ZuCo_Slides.pptx"
CHARTS = HERE / "figures" / "slides"
W, H = 13.333, 7.5
STAR = "\u2726"


def rgb(hex_colour: str) -> RGBColor:
    return RGBColor.from_string(hex_colour.lstrip("#"))


class Deck:
    def __init__(self, theme: dict, meta: dict):
        self.t, self.c, self.f, self.s = theme, theme["colours"], theme["fonts"], theme["sizes"]
        self.m = theme.get("motifs", {})
        self.meta = meta
        template = theme.get("template")
        self.prs = Presentation(str(HERE / template) if template else None)
        self.prs.slide_width, self.prs.slide_height = Inches(W), Inches(H)
        self.layout = self.prs.slide_layouts[6 if len(self.prs.slide_layouts) > 6 else -1]
        self.slides = []

    # ------------------------------------------------------------------ basics

    def new(self, title: str | None, notes: str = ""):
        slide = self.prs.slides.add_slide(self.layout)
        if not self.t.get("template"):
            fill = slide.background.fill
            fill.solid()
            fill.fore_color.rgb = rgb(self.c["background"])
        if title:
            self.textbox(slide, 0.7, 0.34, 9.5, 0.95, [(title, {"font": self.f["title"], "size":
                         self.s["title"], "colour": self.c["title"]})], anchor=MSO_ANCHOR.MIDDLE)
            self.title_motifs(slide)
        if notes:
            slide.notes_slide.notes_text_frame.text = notes
        self.slides.append(slide)
        return slide

    def shape(self, slide, kind, x, y, w, h, fill=None, line=None, line_pt=None):
        sh = slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
        if fill:
            sh.fill.solid()
            sh.fill.fore_color.rgb = rgb(fill)
        else:
            sh.fill.background()
        if line:
            sh.line.color.rgb = rgb(line)
            sh.line.width = Pt(line_pt or self.m.get("panel_border_pt", 1.25))
        else:
            sh.line.fill.background()
        sh.shadow.inherit = False
        return sh

    def textbox(self, slide, x, y, w, h, paragraphs, anchor=MSO_ANCHOR.TOP, align=PP_ALIGN.LEFT,
                shape=None):
        """paragraphs: list of (text, options) or list of lists of runs [(text, options), ...].
        options: font, size, colour, bold, italic, bullet, space (points after), align."""
        box = shape or slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = box.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = anchor
        for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
            setattr(tf, side, Inches(0.05))
        for i, para in enumerate(paragraphs):
            runs = para if isinstance(para, list) else [para]
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            first = runs[0][1]
            p.alignment = first.get("align", align)
            p.space_after = Pt(first.get("space", 6))
            if first.get("bullet"):
                self._bullet(p, first.get("bullet_colour", self.c["accent_dark"]))
            for text, o in runs:
                r = p.add_run()
                r.text = text
                font = r.font
                font.name = o.get("font", self.f["body"])
                font.size = Pt(o.get("size", self.s["body"]))
                font.bold = o.get("bold", False)
                font.italic = o.get("italic", False)
                font.color.rgb = rgb(o.get("colour", self.c["text"]))
        return box

    def _bullet(self, p, colour: str) -> None:
        ppr = p._p.get_or_add_pPr()
        ppr.set("marL", str(Inches(0.38)))
        ppr.set("indent", str(-Inches(0.38)))
        for tag in ("a:buNone", "a:buChar", "a:buAutoNum"):
            for el in ppr.findall(qn(tag)):
                ppr.remove(el)
        clr = etree.SubElement(ppr, qn("a:buClr"))
        etree.SubElement(clr, qn("a:srgbClr")).set("val", colour.lstrip("#"))
        etree.SubElement(ppr, qn("a:buSzPct")).set("val", "80000")
        etree.SubElement(ppr, qn("a:buFont")).set("typeface", "Zapf Dingbats")
        etree.SubElement(ppr, qn("a:buChar")).set("char", STAR)

    def body(self, text, **o):
        base = {"size": self.s["body"]}
        base.update(o)
        return (text, base)

    def bullets(self, slide, x, y, w, h, items, size=None, space=10):
        size = size or self.s["body"]
        paras = []
        for item in items:
            if isinstance(item, tuple):          # (bold lead, rest)
                paras.append([(item[0], {"size": size, "bold": True, "bullet": True, "space": space}),
                              (item[1], {"size": size})])
            else:
                paras.append((item, {"size": size, "bullet": True, "space": space}))
        return self.textbox(slide, x, y, w, h, paras)

    # ------------------------------------------------------------------ decorations

    def star(self, slide, x, y, size, colour):
        if self.m.get("stars", True):
            self.shape(slide, MSO_SHAPE.STAR_4_POINT, x, y, size, size, fill=colour)

    def stacked_bars(self, slide, x, y, w, bar_h=0.13, gap=0.07):
        if not self.m.get("stacked_bars", True):
            return
        for i, colour in enumerate((self.c["accent"], self.c["title"], self.c["secondary"])):
            self.shape(slide, MSO_SHAPE.RECTANGLE, x, y + i * (bar_h + gap), w, bar_h, fill=colour)

    def checkerboard(self, slide, x, y, cols, rows=2, cell=0.17):
        if not self.m.get("checkerboard", True):
            return
        for r in range(rows):
            for col in range(cols):
                colour = self.c["title"] if (r + col) % 2 == 0 else self.c["accent"]
                self.shape(slide, MSO_SHAPE.RECTANGLE, x + col * cell, y + r * cell, cell, cell, fill=colour)

    def title_motifs(self, slide):
        self.stacked_bars(slide, 10.95, 0.5, 1.75)
        self.star(slide, 10.42, 0.47, 0.36, self.c["title"])

    def footer(self, slide, number: int, total: int):
        self.checkerboard(slide, 0.7, 6.92, 8, rows=2, cell=0.15)
        if not self.m.get("footer_pill", True):
            return
        pill = self.shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, 8.25, 6.9, 4.45, 0.38, fill=self.c["title"])
        pill.adjustments[0] = 0.5
        name = (self.meta.get("student") or "").split()
        who = f"{name[0]} {name[-1]}" if len(name) > 1 else (name[0] if name else "")
        course = (self.meta.get("course") or "").split(" New")[0]
        text = f"  {STAR}  ".join(x for x in (who.upper(), course.upper(), f"{number} / {total}") if x)
        self.textbox(slide, 0, 0, 0, 0, [(text, {"size": 11, "colour": self.c["on_dark"], "align":
                     PP_ALIGN.CENTER, "space": 0})], anchor=MSO_ANCHOR.MIDDLE, shape=pill)

    # ------------------------------------------------------------------ content blocks

    def panel(self, slide, path: Path | None, x, y, w, h, caption: str | None = None, pad=0.12):
        """A figure on a cream card with a thin brown border, fitted without distortion."""
        cap_h = 0.42 if caption else 0
        self.shape(slide, MSO_SHAPE.RECTANGLE, x, y, w, h, fill=self.c["panel"], line=self.c["panel_border"])
        if path is None:
            self.textbox(slide, x, y, w, h, [(C.missing("figure"), {"size": self.s["small"]})],
                         anchor=MSO_ANCHOR.MIDDLE, align=PP_ALIGN.CENTER)
        else:
            iw, ih = Image.open(path).size
            bw, bh = w - 2 * pad, h - 2 * pad - cap_h
            scale = min(bw / iw, bh / ih)
            pw, ph = iw * scale, ih * scale
            slide.shapes.add_picture(str(path), Inches(x + (w - pw) / 2), Inches(y + pad + (bh - ph) / 2),
                                     Inches(pw), Inches(ph))
        if caption:
            self.textbox(slide, x + pad, y + h - cap_h - 0.04, w - 2 * pad, cap_h,
                         [(caption, {"font": self.f["caption"], "italic": True, "size": self.s["caption"],
                                     "colour": self.c["muted"], "align": PP_ALIGN.CENTER, "space": 0})],
                         anchor=MSO_ANCHOR.MIDDLE)

    def chip(self, slide, x, y, w, h, number: str, label: str, colour=None):
        """A colour-chip card: a coloured top, then a big number and its label."""
        self.shape(slide, MSO_SHAPE.RECTANGLE, x, y, w, h, fill=self.c["panel"], line=self.c["panel_border"])
        top, num_h = h * 0.22, h * 0.34
        self.shape(slide, MSO_SHAPE.RECTANGLE, x + 0.1, y + 0.1, w - 0.2, top, fill=colour or self.c["accent"])
        # Cooper Black is wide: about 0.62 em per character, so shrink long numbers to fit one line
        size = min(self.s["big_number"], (w - 0.35) * 72 / (0.62 * max(len(number), 1)), num_h * 72 * 0.85)
        self.textbox(slide, x + 0.12, y + 0.14 + top, w - 0.24, num_h,
                     [(number, {"font": self.f["title"], "size": size, "colour": self.c["title"], "space": 0})],
                     anchor=MSO_ANCHOR.MIDDLE)
        self.textbox(slide, x + 0.12, y + 0.16 + top + num_h, w - 0.24, h - top - num_h - 0.25,
                     [(label, {"size": self.s["caption"], "bold": True, "colour": self.c["text"], "space": 0})])

    def quote(self, slide, x, y, w, h, text: str, size=None):
        """An italic serif takeaway with two sparkles beside it."""
        self.star(slide, x, y + 0.05, 0.3, self.c["accent_dark"])
        self.star(slide, x, y + 0.45, 0.3, self.c["title"])
        self.textbox(slide, x + 0.45, y, w - 0.45, h,
                     [(text, {"font": self.f["caption"], "italic": True, "size": size or self.s["body"],
                              "colour": self.c["title"]})])

    def table(self, slide, x, y, w, header, rows, size=None, col_w=None, row_h=0.42):
        size = size or self.s["small"]
        shape = slide.shapes.add_table(len(rows) + 1, len(header), Inches(x), Inches(y), Inches(w),
                                       Inches(row_h * (len(rows) + 1)))
        tbl = shape.table
        tbl.first_row = True
        tbl.horz_banding = False
        style = shape._element.graphic.graphicData.tbl.tblPr
        for el in style.findall(qn("a:tableStyleId")):
            el.text = "{5940675A-B579-460E-94D1-54222C63F5DA}"   # "No Style, Table Grid"
        if col_w:
            for i, cw in enumerate(col_w):
                tbl.columns[i].width = Inches(cw)
        for i, values in enumerate([header, *rows]):
            for j, value in enumerate(values):
                cell = tbl.cell(i, j)
                cell.fill.solid()
                cell.fill.fore_color.rgb = rgb(self.c["title"] if i == 0 else
                                               (self.c["panel"] if i % 2 else self.c["background"]))
                cell.margin_left = cell.margin_right = Inches(0.08)
                cell.margin_top = cell.margin_bottom = Inches(0.04)
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                tf = cell.text_frame
                tf.word_wrap = True
                p = tf.paragraphs[0]
                p.text = ""
                r = p.add_run()
                r.text = str(value)
                r.font.name = self.f["body"]
                r.font.size = Pt(size)
                r.font.bold = i == 0 or j == 0
                r.font.color.rgb = rgb(self.c["on_dark"] if i == 0 else self.c["text"])
            tbl.rows[i].height = Inches(row_h)
        self._table_borders(tbl)
        return shape

    def _table_borders(self, tbl):
        colour = self.c["panel_border"].lstrip("#")
        for row in tbl.rows:
            for cell in row.cells:
                tcpr = cell._tc.get_or_add_tcPr()
                for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
                    ln = etree.SubElement(tcpr, qn(tag), w=str(Pt(0.75)))
                    fill = etree.SubElement(ln, qn("a:solidFill"))
                    etree.SubElement(fill, qn("a:srgbClr")).set("val", colour)
                # the borders must come before the cell fill in the schema order
                fills = [el for el in tcpr if el.tag in (qn("a:solidFill"), qn("a:noFill"))]
                for el in fills:
                    tcpr.remove(el)
                    tcpr.append(el)

    def flow(self, slide, x, y, w, h, steps):
        """Boxes joined by arrows (the decoding pipeline), drawn as native shapes."""
        n = len(steps)
        gap = 0.32
        bw = (w - gap * (n - 1)) / n
        for i, (label, colour) in enumerate(steps):
            bx = x + i * (bw + gap)
            box = self.shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, bx, y, bw, h, fill=colour,
                             line=self.c["panel_border"])
            box.adjustments[0] = 0.12
            dark = colour == self.c["title"]
            self.textbox(slide, 0, 0, 0, 0, [(label, {"size": 15, "bold": True, "align": PP_ALIGN.CENTER,
                         "colour": self.c["on_dark"] if dark else self.c["text"], "space": 0})],
                         anchor=MSO_ANCHOR.MIDDLE, shape=box)
            if i < n - 1:
                self.shape(slide, MSO_SHAPE.RIGHT_ARROW, bx + bw + 0.05, y + h / 2 - 0.11, gap - 0.1, 0.22,
                           fill=self.c["title"])

    def save(self) -> Path:
        total = len(self.slides)
        for i, slide in enumerate(self.slides, 1):
            if i > 1:
                self.footer(slide, i, total)
        props = self.prs.core_properties
        props.author = props.last_modified_by = self.meta.get("student") or ""
        props.title = self.meta.get("title") or ""
        props.comments = ""
        self.prs.save(OUT)
        return OUT


# ---------------------------------------------------------------------------------------------- slides

def cover(d: Deck, res: Results):
    m = d.meta
    s = d.new(None, notes=(
        "This project asks whether EEG recorded during reading can identify the sentence being read, for "
        "readers the model has never seen. I tested it on ZuCo 1.0 and 2.0 with strict controls. The short "
        "answer is no, and the interesting part is why other setups seem to say yes."))
    c = d.c
    d.shape(s, MSO_SHAPE.RECTANGLE, 0.7, 0.75, 4.3, 5.75, fill=c["title"])
    for r in range(4):
        for col in range(6):
            colour = c["title"] if (r + col) % 2 == 0 else c["accent"]
            d.shape(s, MSO_SHAPE.RECTANGLE, 3.35 + col * 0.24, 4.95 + r * 0.24, 0.24, 0.24, fill=colour)
    trials = sum((res.nb.trials(ds) or (0, 0))[0] for ds in DATASETS)
    readers = sum(res.nb.subjects(ds) or 0 for ds in DATASETS)
    d.shape(s, MSO_SHAPE.RECTANGLE, 1.15, 1.35, 2.75, 3.15, fill=c["panel"], line=c["panel"])
    d.shape(s, MSO_SHAPE.RECTANGLE, 1.3, 1.5, 2.45, 1.6, fill=c["accent"])
    d.textbox(s, 1.3, 3.2, 2.45, 1.25, [
        ("ZuCo 1.0 + 2.0", {"size": 17, "bold": True, "colour": c["text"], "space": 2}),
        (f"{trials:,} reading trials", {"size": 14, "colour": c["text"], "space": 0}),
        (f"{readers} readers", {"size": 14, "colour": c["text"], "space": 0})])
    d.star(s, 4.35, 1.0, 0.45, c["accent"])
    d.star(s, 1.0, 5.25, 0.32, c["secondary"])
    d.textbox(s, 5.6, 0.85, 7.2, 2.5, [(m.get("title", ""), {"font": d.f["title"],
              "size": d.s["cover_title"], "colour": c["title"], "space": 0})], anchor=MSO_ANCHOR.BOTTOM)
    d.stacked_bars(s, 5.65, 3.55, 2.3)
    d.textbox(s, 8.2, 3.42, 4.6, 0.7, [(m.get("subtitle", ""), {"font": d.f["caption"], "italic": True,
              "size": 16, "colour": c["accent_dark"]})])
    d.textbox(s, 5.6, 4.45, 7.2, 2.1, [
        (m.get("student", ""), {"size": 22, "bold": True, "colour": c["title"], "space": 2}),
        (f"Student ID {m.get('student_id', '')}  {STAR}  {m.get('department', '')}", {"size": 16,
         "space": 10}),
        (f"{m.get('course', '')}: {m.get('project', '')}", {"size": 16, "space": 2}),
        (f"Instructor: {m.get('instructor', '')}", {"size": 16, "space": 2}),
        (m.get("submission_date", ""), {"size": 16, "space": 2})])
    pill = d.shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, 5.6, 6.62, 7.1, 0.42, fill=c["title"])
    pill.adjustments[0] = 0.5
    d.textbox(s, 0, 0, 0, 0, [(f"  {STAR}  ".join(("PREPROCESS", "REPRESENT", "DECODE", "CONTROL", "TEST")),
              {"size": 12, "colour": c["on_dark"], "align": PP_ALIGN.CENTER, "space": 0})],
              anchor=MSO_ANCHOR.MIDDLE, shape=pill)


def question(d: Deck, res: Results):
    s = d.new("What the project asks", notes=(
        "The brief has six parts. I will go through them in this order, and the last slides answer each one. "
        "The key word in my question is 'new reader': the model never sees the test person or the test "
        "sentences during training."))
    d.textbox(s, 0.7, 1.45, 7.1, 5.2, [
        ([("1  ", {"font": d.f["title"], "colour": d.c["accent_dark"], "space": 9}),
          ("Preprocess ZuCo EEG and check it is real", {})]),
        ([("2  ", {"font": d.f["title"], "colour": d.c["accent_dark"], "space": 9}),
          ("Build representations, one fine-tuned on ZuCo with self-supervision", {})]),
        ([("3  ", {"font": d.f["title"], "colour": d.c["accent_dark"], "space": 9}),
          ("Decode the sentence and beat a noise-input control", {})]),
        ([("4  ", {"font": d.f["title"], "colour": d.c["accent_dark"], "space": 9}),
          ("Test robustness to signal quality", {})]),
        ([("5  ", {"font": d.f["title"], "colour": d.c["accent_dark"], "space": 9}),
          ("Generalise to unseen subjects and the other dataset", {})]),
        ([("6  ", {"font": d.f["title"], "colour": d.c["accent_dark"], "space": 9}),
          ("Explain what the EEG does and does not capture", {})])])
    d.shape(s, MSO_SHAPE.RECTANGLE, 8.3, 1.6, 4.4, 4.6, fill=d.c["panel"], line=d.c["panel_border"])
    d.quote(s, 8.55, 1.9, 4.0, 4.1, "Can EEG tell which sentence a new reader is reading, better than "
            "every control that holds no brain signal?", size=24)


def data(d: Deck, res: Results):
    nb = res.nb
    lines = []
    for ds in DATASETS:
        tr, bl = nb.trials(ds) or (0, 0), nb.blocked(ds) or {}
        lines.append((f"{DS_NAME[ds]}: ", f"{nb.subjects(ds)} readers, {tr[0]:,} trials, {tr[1]} sentences "
                      f"({bl.get('train', '?')} train / {bl.get('test', '?')} test)"))
    tests = sum(len((nb.split_subjects(ds) or {}).get("test", [])) for ds in DATASETS)
    s = d.new("Data and preprocessing", notes=(
        "Normal Reading task of both datasets, every subject. A trial is kept when 2 seconds of EEG exist "
        "and less than 90 percent of it is missing. Test sentences are held out in contiguous blocks with buffer "
        "sentences removed, and test readers are held out entirely. The checks on the right, reading time "
        "and channel correlation against electrode distance, show the signal behaves like EEG."))
    d.bullets(s, 0.7, 1.45, 5.9, 5.2, lines + [
        ("Split: ", f"{tests} test readers never seen; test sentences in contiguous blocks"),
        ("Filter: ", "0.5-45 Hz band-pass, 50 Hz notch, 500 → 200 Hz"),
        ("Window: ", "first 2 s per sentence, robust z-score per channel"),
        ("Montage: ", "105 channels → 19 standard 10-20 sites for foundation models")], size=18, space=9)
    d.panel(s, C.notebook_figure("p2_preproc_example.png"), 6.9, 1.5, 5.8, 2.55,
            "One channel before and after preprocessing")
    d.panel(s, C.notebook_figure("p2_channel_check.png"), 6.9, 4.2, 5.8, 2.5,
            "Correlation falls with electrode distance")


def representations(d: Deck, res: Results):
    s = d.new("Ten EEG representations", notes=(
        "A is the classic baseline. B, E and F are frozen foundation models pretrained on large clinical EEG "
        "collections. C is the self-supervised one the brief asks for: CBraMod fine-tuned on ZuCo by "
        "reconstructing masked patches. D uses ZuCo's own word-level EEG at each fixation. EA is Euclidean "
        "Alignment, which whitens each person's data with their own covariance. One caveat: C version 1 "
        "saw training readers' EEG on the test sentences, never the text and never the test readers."))
    left = [("A  Band-power: ", "log power, 5 bands × 105 channels"),
            ("B  CBraMod: ", "frozen foundation model"),
            ("C  CBraMod + SSL: ", "masked-patch fine-tuning on ZuCo"),
            ("D  Word-level EEG: ", "band power at each fixation")]
    right = [("E  LaBraM: ", "frozen foundation model"),
             ("F  EEGPT: ", "frozen foundation model"),
             ("+EA: ", "Euclidean Alignment for A, B, E, F (label-free, per person)")]
    d.bullets(s, 0.7, 1.5, 6.1, 3.4, left, size=20, space=16)
    d.bullets(s, 7.0, 1.5, 5.7, 3.4, right, size=20, space=16)
    d.shape(s, MSO_SHAPE.RECTANGLE, 0.7, 5.05, 12.0, 1.55, fill=d.c["panel"], line=d.c["panel_border"])
    rs = res.run_settings()
    d.quote(s, 0.95, 5.25, 11.6, 1.2, "C is the self-supervised representation the brief asks for. Version 1 "
            "saw training readers' EEG on the test sentences (no text, no test readers), and ran the short "
            f"schedule (RUN_FAST = {rs.get('run_fast', '?')}).", size=17)


def method(d: Deck, res: Results):
    h = res.headline()
    s = d.new("How decoding is tested", notes=(
        "Decoding is retrieval. Each sentence gets a fixed text embedding. A head learns to map EEG to that "
        "space using training readers and training sentences only. For a test trial we rank all test "
        "sentences and record the rank of the right one, as mean reciprocal rank. Every control goes "
        f"through exactly the same pipeline. All {h['family']} p-values are corrected together with "
        "Benjamini-Hochberg."))
    c = d.c
    d.flow(s, 0.7, 1.6, 12.0, 1.15, [("ZuCo EEG", c["panel"]), ("Preprocess", c["panel"]),
                                       ("Representation A-F", c["accent"]), ("Head: ridge or MLP", c["accent"]),
                                       ("Rank all test sentences", c["secondary"]), ("MRR + permutation test",
                                                                                     c["title"])])
    cols = [("Split", ["Unseen readers × unseen sentence blocks", "Buffer sentences dropped",
                       "Leave-subjects-out CV as a check"]),
            ("Controls (no brain signal)", ["Noise input", "Shuffled EEG-sentence pairs",
                                            "Sentence length only", "Trial position only"]),
            ("Statistics", ["Permutation test vs chance", "Paired test vs noise",
                            f"BH-FDR over {h['family']} tests"])]
    for i, (head, items) in enumerate(cols):
        x = 0.7 + i * 4.1
        d.shape(s, MSO_SHAPE.RECTANGLE, x, 3.2, 3.8, 3.4, fill=c["panel"], line=c["panel_border"])
        d.textbox(s, x + 0.2, 3.3, 3.4, 0.55, [(head, {"font": d.f["title"], "size": 19, "colour": c["title"]})])
        d.bullets(s, x + 0.2, 3.95, 3.45, 2.6, items, size=16, space=8)


def headline(d: Deck, res: Results, charts: dict):
    h, lo = res.headline(), res.loso()
    s = d.new("Nothing survives correction", notes=(
        f"Out of {h['settings']} EEG settings, {h['q_chance']} beat chance after correction and "
        f"{h['q_noise']} beat the noise control. Before correction {h['p_uncorrected']} reach p below 0.05, "
        f"about the {h['expected_by_chance']:.0f} you expect from luck alone, and the p-values are spread "
        f"evenly, which is what no effect looks like. Leave-subjects-out cross-validation agrees: "
        f"{lo['significant']} of {lo['tests']}."))
    d.chip(s, 0.7, 1.5, 3.0, 2.45, f"{h['q_chance']} / {h['settings']}",
           f"EEG settings above chance after BH-FDR ({h['family']} tests)")
    d.chip(s, 0.7, 4.15, 3.0, 2.45, f"{lo['significant']} / {lo['tests']}",
           "leave-subjects-out tests where EEG beats noise", colour=d.c["secondary"])
    d.panel(s, charts["headline"], 4.0, 1.5, 8.7, 5.1,
            f"Left: p-values look like no effect. Right: smallest q is {f3(h['min_q_chance'])}")


def closest(d: Deck, res: Results):
    best = res.best_rows().set_index("dataset")
    s = d.new("Best settings vs. controls", notes=(
        "These are the two best settings found after the fact, one per dataset. Even these do not survive "
        "correction, and a model that only knows sentence length is close or higher. Picking the best of 160 "
        "always finds something; the correction is what stops it being read as a result."))
    rows = []
    for label, col in (("EEG (best setting)", "mrr"), ("Chance", "chance_mrr"), ("Noise input", "mrr_noise input"),
                       ("Sentence length only", "mrr_length-only"), ("Trial position only", "mrr_trial position")):
        rows.append([label] + [f3(best.loc[ds, col]) for ds in DATASETS])
    rows.append(["p / q vs chance"] + [f"{pq(best.loc[ds, 'p_perm'])} / {pq(best.loc[ds, 'q_global_vs_chance'])}"
                                       for ds in DATASETS])
    header = ["MRR"] + [f"{DS_NAME[ds]}: {C.short(best.loc[ds, 'representation'])}" for ds in DATASETS]
    d.table(s, 0.7, 1.55, 7.4, header, rows, size=17, col_w=[3.0, 2.2, 2.2], row_h=0.6)
    d.shape(s, MSO_SHAPE.RECTANGLE, 8.6, 1.55, 4.1, 4.2, fill=d.c["panel"], line=d.c["panel_border"])
    d.quote(s, 8.85, 1.8, 3.7, 3.8, f"The best ZuCo 1.0 setting ({best.loc['zuco1', 'representation']}) is "
            f"{f3(best.loc['zuco1', 'mrr'])}; sentence length alone gets "
            f"{f3(best.loc['zuco1', 'mrr_length-only'])}.", size=20)


def shortcuts(d: Deck, res: Results, charts: dict):
    pr = res.probe_best("session position")
    s = d.new("Why random splits mislead", notes=(
        "Every reader sees the sentences in almost the same order. With a random split, a test sentence sits "
        "between training sentences recorded just before and after it, so slow drifts give away its place. "
        f"Trial position alone, no EEG, reaches {f3(res.position_shortcut('zuco1', 'random'))} on a random "
        f"split. The EEG carries this drift: a probe predicts session position with R squared up to "
        f"{f3(pr['eeg'].score)}. That is why the blocked split is the headline."))
    d.panel(s, charts["shortcut"], 0.7, 1.5, 8.3, 5.1, "Unseen readers: random split (light) vs blocked (dark)")
    d.chip(s, 9.35, 1.5, 3.35, 2.45, f3(res.position_shortcut("zuco1", "random")),
           "trial position only, random split (ZuCo 1.0, no EEG)")
    d.chip(s, 9.35, 4.15, 3.35, 2.45, f3(res.position_shortcut("zuco1", "blocked")),
           f"the same control, blocked split (chance {f3(res.chance('zuco1'))})", colour=d.c["secondary"])


def subjects(d: Deck, res: Results, charts: dict):
    lo, hi = res.subject_range("baseline")
    nlo, nhi = res.subject_range("subject-normalized")
    s = d.new("The EEG knows who is reading", notes=(
        f"A linear probe identifies the reader with balanced accuracy {f3(lo)} to {f3(hi)}, against chance of "
        f"{f3(res.subject_chance('zuco1'))} and {f3(res.subject_chance('zuco2'))}. Normalising each person's "
        f"features removes it, down to {f3(nlo)} to {f3(nhi)}, but sentence decoding does not improve either. "
        "Identity is not hiding a sentence signal."))
    d.panel(s, charts["subject"], 0.7, 1.5, 8.3, 5.1, "Subject-ID probe: raw features vs per-person normalised")
    d.chip(s, 9.35, 1.5, 3.35, 2.45, f"{f2s(lo)}-{f2s(hi)}", "subject-ID accuracy, raw features")
    d.chip(s, 9.35, 4.15, 3.35, 2.45, f"{f2s(nlo)}-{f2s(nhi)}", "after per-person normalisation",
           colour=d.c["secondary"])


def f2s(x: float) -> str:
    return f"{x:.2f}"


def words(d: Deck, res: Results, charts: dict):
    v = {k: res.word_value("zuco1", "content vs function word", k)
         for k in ("EEG", "Control: fixation measures only", "EEG + fixation measures")}
    s = d.new("Word level: eyes beat EEG", notes=(
        "At the word level, eye-tracking measures alone tell content words from function words and predict "
        "word length and frequency. EEG on its own stays near chance, and adding it to the eye-tracking "
        "features changes little. People look longer at long and rare words; that is the signal."))
    d.panel(s, charts["word"], 0.7, 1.5, 12.0, 3.7, "Word-level probes on unseen readers (dashed: chance)")
    d.quote(s, 0.9, 5.45, 11.6, 1.2, f"Content vs function word, ZuCo 1.0: eye tracking "
            f"{f3(v['Control: fixation measures only'])}, EEG {f3(v['EEG'])}, both "
            f"{f3(v['EEG + fixation measures'])} (balanced accuracy, chance "
            f"{f3(res.word_level().query('task == \"content vs function word\"').chance.iloc[0])}).", size=19)


def ssl(d: Deck, res: Results):
    header, rows = res.ssl_rows()
    keep = [r for r in rows if r[0].startswith(("Sentence MRR", "Subject ID at 10", "Subject ID, 30"))]
    s = d.new("Fine-tuning: C against B", notes=(
        "The self-supervised model C does not decode sentences above chance, and neither does frozen B, so "
        "fine-tuning has no decoding gain to show. It does make the representation more fragile: under noise "
        "and missing channels C keeps less information than B. With the short schedule, masked "
        "reconstruction seems to fit this recording setup rather than language."))
    rows2 = [[r[0].replace(" (chance ", "\n(chance ").replace(" (P6)", ""), r[1], r[2], r[3]] for r in keep]
    d.table(s, 0.7, 1.5, 8.6, ["Measure", "Dataset", "B frozen", "C fine-tuned"], rows2, size=15,
            col_w=[4.2, 1.6, 1.4, 1.4], row_h=0.66)
    d.shape(s, MSO_SHAPE.RECTANGLE, 9.65, 1.5, 3.05, 4.9, fill=d.c["panel"], line=d.c["panel_border"])
    d.quote(s, 9.85, 1.75, 2.75, 4.5, "Self-supervision on ZuCo did not teach the encoder language, and it "
            "made it more fragile.", size=19)


def robustness(d: Deck, res: Results, charts: dict):
    hz = {ds: {hd: res.p6b_value(ds, "A", hd, "noise", "0") for hd in ("standard", "quality")}
          for ds in DATASETS}
    dlo, dhi = res.decoding_under_damage()
    s = d.new("Robustness to signal quality", notes=(
        f"Sentence decoding is at chance clean, so damage cannot make it worse: MRR stays between {f3(dlo)} "
        f"and {f3(dhi)}. So I measured robustness on what the features do hold, subject identity. "
        "Band-power is best clean but collapses at 0 dB; a head that also sees the six quality measures "
        f"recovers it, from {f3(hz['zuco1']['standard'])} to {f3(hz['zuco1']['quality'])} in ZuCo 1.0. Frozen "
        "CBraMod copes best with missing channels."))
    d.panel(s, charts["robustness"], 0.7, 1.5, 8.3, 5.1, "Subject ID as noise rises (colour: representation)")
    d.chip(s, 9.35, 1.5, 3.35, 2.45, f"{f2s(hz['zuco1']['standard'])} → {f2s(hz['zuco1']['quality'])}",
           "band-power at 0 dB, standard → quality-aware head (ZuCo 1.0)")
    d.chip(s, 9.35, 4.15, 3.35, 2.45, f"{f2s(hz['zuco2']['standard'])} → {f2s(hz['zuco2']['quality'])}",
           "the same for ZuCo 2.0", colour=d.c["secondary"])


def generalisation(d: Deck, res: Results, charts: dict):
    lo = res.loso()
    best, other, _ = res.cross_best()
    s = d.new("Generalisation", notes=(
        "Seen readers on new sentences are also at chance. Leave-subjects-out cross-validation tests every "
        f"reader once: {lo['significant']} of {lo['tests']}. Cross-dataset band-power is the one lead: "
        f"{DS_NAME[best.train]} to {DS_NAME[best.test]} gives {f3(best.mrr)}, median p {pq(best.p)}, but that "
        f"is uncorrected and one direction only; the other way gives {f3(other.mrr)}."))
    d.panel(s, charts["generalisation"], 0.7, 1.5, 8.3, 5.1,
            "Left: EEG vs noise, every fold. Right: cross-dataset band-power")
    d.bullets(s, 9.3, 1.6, 3.45, 5.0, [
        ("Seen readers: ", "at chance too"),
        ("All readers (CV): ", f"{lo['significant']} of {lo['tests']}"),
        ("Cross-dataset: ", f"{DS_NAME[best.train]} → {DS_NAME[best.test]} {f3(best.mrr)}, p {pq(best.p)} "
                           "uncorrected, one direction only")], size=17, space=14)


def limitations(d: Deck, res: Results):
    rs = res.run_settings()
    ts = rs.get("test_subjects", {})
    s = d.new("Limitations", notes=(
        "C version 1 saw training readers' EEG on the test sentences; that could only help C, and C still "
        "fails, but a clean version is the first fix. The fixed test set is small, which is why I added "
        "cross-validation for the ridge heads. The run used the fast settings. Two seconds covers only the "
        "first words of a sentence."))
    d.bullets(s, 0.7, 1.5, 12.0, 5.2, [
        ("C version 1: ", "SSL saw training readers' EEG on test sentences (could only help C)"),
        ("Small test set: ", f"{ts.get('zuco1', '?')} + {ts.get('zuco2', '?')} fixed readers; "
                            "CV covers the ridge heads only"),
        ("Fast run: ", f"RUN_FAST = {rs.get('run_fast', '?')}, seeds {rs.get('seeds', '?')}, short SSL schedule"),
        ("2 s window: ", "only the first words of each sentence"),
        ("Input scale: ", "foundation models get z-scored input, not their pretraining scale"),
        ("E, F: ", "added after the robustness study (A, B, C only)")], size=19, space=12)


def conclusion(d: Deck, res: Results):
    h = res.headline()
    s = d.new("What this shows", notes=(
        "With careful controls, EEG does not identify the sentence for a new reader. What the features hold "
        "is the reader and the session, and at the word level the eyes. The protocol is the main "
        "contribution: any future claim of EEG-to-text decoding on ZuCo can be run through the same controls. "
        "Thank you, I am happy to take questions."))
    d.bullets(s, 0.7, 1.5, 7.4, 4.6, [
        ("Answer: ", f"no sentence decoding for new readers ({h['q_chance']} of {h['settings']} settings)"),
        ("What EEG holds: ", "who is reading and when in the session"),
        ("Word level: ", "eye tracking carries the signal"),
        ("Contribution: ", "a control-first protocol others can reuse")], size=20, space=14)
    d.shape(s, MSO_SHAPE.RECTANGLE, 8.6, 1.5, 4.1, 4.6, fill=d.c["panel"], line=d.c["panel_border"])
    d.textbox(s, 8.8, 1.75, 3.7, 1.0, [("Thank you", {"font": d.f["title"], "size": 34, "colour": d.c["title"],
                                                      "align": PP_ALIGN.CENTER})])
    d.star(s, 10.45, 2.85, 0.4, d.c["accent_dark"])
    d.textbox(s, 8.8, 3.45, 3.7, 2.4, [
        ("Questions are welcome", {"font": d.f["caption"], "italic": True, "size": 18, "colour": d.c["title"],
                                   "align": PP_ALIGN.CENTER}),
        (REPO_URL.replace("https://", ""), {"size": 13, "colour": d.c["muted"], "align": PP_ALIGN.CENTER})])


def build(theme_path: Path) -> Path:
    theme = C.load_yaml(theme_path)
    C.use_theme(theme)
    C.FIG_SCALE_W, C.FIG_SCALE_H = 0.72, 1.0
    CHARTS.mkdir(parents=True, exist_ok=True)
    res = Results()
    charts = {"headline": C.headline_figure(res, CHARTS / "headline.png"),
              "shortcut": C.shortcut_figure(res, CHARTS / "shortcut.png"),
              "subject": C.subject_figure(res, CHARTS / "subject.png"),
              "word": C.word_figure(res, CHARTS / "word.png"),
              "robustness": C.robustness_figure(res, CHARTS / "robustness.png"),
              "generalisation": C.generalisation_figure(res, CHARTS / "generalisation.png")}
    d = Deck(theme, C.load_yaml(HERE / "meta.yaml"))
    cover(d, res)
    question(d, res)
    data(d, res)
    representations(d, res)
    method(d, res)
    headline(d, res, charts)
    closest(d, res)
    shortcuts(d, res, charts)
    subjects(d, res, charts)
    words(d, res, charts)
    ssl(d, res)
    robustness(d, res, charts)
    generalisation(d, res, charts)
    limitations(d, res)
    conclusion(d, res)
    return d.save()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--theme", type=Path, default=HERE / "theme.yaml")
    print("wrote", build(ap.parse_args().theme))
