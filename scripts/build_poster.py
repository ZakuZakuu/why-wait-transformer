"""Build the A2 poster from the course template and the figures in `poster/figures/`.

    uv run python scripts/plot_poster_figures.py
    uv run --with python-pptx --with "qrcode[pil]" python scripts/build_poster.py

Keeps the template's header, logo, title/author boxes and footer; replaces the body.
Output: `poster/poster.pptx` (editable in PowerPoint / Google Slides).
"""

from __future__ import annotations

import re
from pathlib import Path

import qrcode
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Cm, Pt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "poster/figures"
REPO_URL = "https://github.com/ZakuZakuu/why-wait-transformer"

INK = RGBColor(0x19, 0x19, 0x19)
MUTED = RGBColor(0x55, 0x55, 0x55)
SERIAL = RGBColor(0x25, 0x7D, 0xE0)
PARALLEL = RGBColor(0xE0, 0x5E, 0x1A)  # slightly darker than the figure orange, for text contrast
HEAD_FILL = RGBColor(0xF3, 0xE8, 0xAA)  # template section-header yellow
HEAD_INK = RGBColor(0xE6, 0x7A, 0x0F)  # template section-header orange
PURPLE = RGBColor(0x70, 0x30, 0xA0)
TAKE_FILL = RGBColor(0xF1, 0xEA, 0xF7)
FONT = "Arial"
BODY = 17

KEEP = {91, 92, 93, 94, 95, 96, 97, 121}  # course bar, footer bars, title, authors, rules, logo

L, LW = 0.6, 20.2
R, RW = 21.4, 20.0
FW = 40.8
HEAD_H = 1.5


def set_text(shape, paragraphs, size=BODY, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, space_after=6):
    """paragraphs: list of str or (str, opts). Markup: **bold**, *italic*, [S]serial[/S], [P]parallel[/P]."""
    tf = shape.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for side in ("margin_left", "margin_right"):
        setattr(tf, side, Cm(0.25))
    tf.margin_top = tf.margin_bottom = Cm(0.1)
    for i, item in enumerate(paragraphs):
        text, opts = (item, {}) if isinstance(item, str) else item
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = opts.get("align", align)
        para.space_after = Pt(opts.get("space_after", space_after))
        if opts.get("bullet"):
            ppr = para._p.get_or_add_pPr()
            ppr.set("marL", str(int(Cm(0.55))))
            ppr.set("indent", str(int(-Cm(0.55))))
            text = "•\t" + text
        for chunk in re.split(r"(\*\*.+?\*\*|\*.+?\*|\[S\].+?\[/S\]|\[P\].+?\[/P\])", text):
            if not chunk:
                continue
            run = para.add_run()
            f = run.font
            f.name, f.size, f.color.rgb = FONT, Pt(opts.get("size", size)), opts.get("color", INK)
            f.bold = opts.get("bold", False)
            if chunk.startswith("**"):
                chunk, f.bold = chunk[2:-2], True
            elif chunk.startswith("*"):
                chunk, f.italic = chunk[1:-1], True
            elif chunk.startswith("[S]"):
                chunk, f.bold, f.color.rgb = chunk[3:-4], True, SERIAL
            elif chunk.startswith("[P]"):
                chunk, f.bold, f.color.rgb = chunk[3:-4], True, PARALLEL
            run.text = chunk


def textbox(slide, x, y, w, h, paragraphs, **kw):
    box = slide.shapes.add_textbox(Cm(x), Cm(y), Cm(w), Cm(h))
    set_text(box, paragraphs, **kw)
    return box


def header(slide, x, y, w, text):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Cm(x), Cm(y), Cm(w), Cm(HEAD_H))
    shape.fill.solid()
    shape.fill.fore_color.rgb = HEAD_FILL
    shape.line.fill.background()
    shape.shadow.inherit = False
    set_text(shape, [(text, {"bold": True, "color": HEAD_INK})], size=21, align=PP_ALIGN.CENTER,
             anchor=MSO_ANCHOR.MIDDLE)
    return y + HEAD_H + 0.25


def picture(slide, name, x, y, w):
    path = FIG / name
    with Image.open(path) as im:
        h = w * im.height / im.width
    slide.shapes.add_picture(str(path), Cm(x), Cm(y), Cm(w), Cm(h))
    return y + h


def qr_png() -> Path:
    path = FIG / "qr_github.png"
    qr = qrcode.QRCode(border=1, box_size=12)
    qr.add_data(REPO_URL)
    qr.make(fit=True)
    qr.make_image(fill_color="black", back_color="white").save(path)
    return path


def main() -> None:
    prs = Presentation(str(ROOT / "poster/template/Poster_LLM.pptx"))
    slide = prs.slides[0]
    for shape in list(slide.shapes):
        if shape.shape_id not in KEEP:
            shape._element.getparent().remove(shape._element)
    by_id = {s.shape_id: s for s in slide.shapes}

    # ---- header
    set_text(by_id[91], [("CSC5051 Natural Language Processing · Final Project (Track B2 × Stanford CS336)",
                          {"bold": True, "color": RGBColor(0xFF, 0xFF, 0xFF)})], size=19, align=PP_ALIGN.CENTER,
             anchor=MSO_ANCHOR.MIDDLE)
    set_text(by_id[92], [("NLP Course of CUHK-SZ", {"bold": True, "color": RGBColor(0xFF, 0xFF, 0xFF)})], size=17,
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    set_text(by_id[94], [("Why Did Most Transformers Return to Serial Blocks?", {"bold": True})], size=34,
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    set_text(by_id[95], [
        ("A controlled, from-scratch comparison of Parallel and Serial Attention + MLP blocks",
         {"size": 21, "color": MUTED, "align": PP_ALIGN.CENTER}),
        ("**Author:** Shanzhao Ruan        **Student ID:** 226040466        **Email:** 226040466@link.cuhk.edu.cn",
         {"size": 20, "align": PP_ALIGN.CENTER}),
    ], align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    by_id[94].top, by_id[94].height = Cm(1.7), Cm(2.0)
    by_id[95].top, by_id[95].height = Cm(3.9), Cm(3.2)

    # ---- row 1: question | setup
    y0 = 8.0
    y = header(slide, L, y0, LW, "1  The question")
    textbox(slide, L, y, LW, 12.0, [
        ("Stanford CS336, Lecture 3: *“A few models (GPT-J, PaLM, GPT-NeoX) do parallel layers … "
         "Most models now use serial layers.”* The slide does not say why.", {"space_after": 10}),
        ("A [P]Parallel[/P] block feeds the same input to Attention and MLP, so both run side by side and can share "
         "matrix multiplies; PaLM reported ~15% faster training at scale. Yet Llama, Qwen and DeepSeek all use "
         "[S]Serial[/S] blocks (Cohere’s Command A is an exception).", {"space_after": 10}),
        ("Is Parallel avoided because of a quality cost, or because its speed gain only pays off in some settings?",
         {"bold": True, "size": 19, "color": PURPLE, "space_after": 10}),
        ("**Approach (Track B2).** We wrote the whole stack from scratch (byte-level BPE, decoder, AdamW, training "
         "loop, profiler), compared the two blocks under matched controls, and committed every prediction "
         "before running the experiment.", {}),
    ])
    y = header(slide, R, y0, RW, "2  Setup: two blocks, everything else matched")
    y = picture(slide, "fig_blocks.png", R + 3.0, y, 14.0) + 0.1
    textbox(slide, R, y, RW, 3.6, [
        ("Matched: tokenizer, FineWeb data and order, initial weights, 32K-token batches, cosine schedule, bf16, "
         "token budget.", {"bullet": True, "size": 16, "space_after": 3}),
        ("8-layer models d256 / d512 / d768 (9–64M params), 25M–500M tokens; learning rate tuned per arm; "
         "2 seeds; NLL on held-out documents.", {"bullet": True, "size": 16, "space_after": 0}),
    ])

    # ---- row 2: finding 1 (full width)
    y = header(slide, L, 21.0, FW, "3  Finding 1 · Parallel’s quality edge is an early-training effect")
    y = picture(slide, "fig_quality.png", L + 1.4, y, 38.0) + 0.15
    textbox(slide, L, y, FW / 2, 3.4, [
        ("Early in training [P]Parallel[/P] is clearly ahead (by up to 0.46 nats). The lead shrinks with training "
         "and flips sign.", {"bullet": True}),
        ("With about 10 or more training tokens per parameter, [S]Serial[/S] wins in every cell and seed, by a small, stable "
         "0.01–0.03 nats.", {"bullet": True}),
    ])
    textbox(slide, L + FW / 2, y, FW / 2, 3.4, [
        ("Tune each arm: Parallel tolerates higher learning rates. With one shared lr the 500M-token gap looked "
         "3× larger (0.043 vs. 0.014 nats).", {"bullet": True}),
        ("**Not supported:** our pre-registered “the gap keeps growing with D/N”. It plateaus instead.",
         {"bullet": True}),
    ])

    # ---- row 3: finding 2 | finding 3
    y0 = y + 3.5
    y = header(slide, L, y0, LW, "4  Finding 2 · Where Serial uses the attention output")
    y = picture(slide, "fig_mechanism.png", L + (LW - 16.0) / 2, y, 16.0) + 0.1
    textbox(slide, L, y, LW, 54.7 - y, [
        ("Swapping *a* for another text’s *a* hurts at least as much as removing it: the MLP reads its content.",
         {"bullet": True, "size": 16, "space_after": 3}),
        ("Middle layers barely care (< 0.08 nats); the dependence sits in L0–L1 and L7.",
         {"bullet": True, "size": 16, "space_after": 3}),
        ("**Failure case.** We predicted that injecting *a* into Parallel’s L0 would hurt less than removing it "
         "from Serial’s L0. It hurt 13× more: L0 breaks under any input change, so its bars do not measure "
         "dependence alone.", {"bullet": True, "size": 16, "space_after": 0}),
    ])
    y = header(slide, R, y0, RW, "5  Finding 3 · Speed gain depends on the setting")
    y = picture(slide, "fig_system.png", R + 0.5, y, 19.0) + 0.1
    textbox(slide, R, y, RW, 54.7 - y, [
        ("Unfused, both run at the same speed. Fusions only Parallel allows add 7–9% throughput and cut batch-1 "
         "latency by 16–20% vs. the best Serial fusion.", {"bullet": True, "size": 16, "space_after": 3}),
        ("In 2-way tensor parallelism Parallel needs 1 all-reduce per layer instead of 2: ≈ 12–14% of prefill "
         "time (all-reduce measured, share estimated).", {"bullet": True, "size": 16, "space_after": 6}),
        ("*Scope: ≤ 64M params, ≤ 500M tokens (≤ 59 tokens/param), 2 seeds, single-GPU training.*",
         {"size": 14, "color": MUTED, "space_after": 0}),
    ])

    # ---- row 4: takeaway
    y0, h = 54.9, 3.35
    box = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Cm(L), Cm(y0), Cm(FW), Cm(h))
    box.fill.solid()
    box.fill.fore_color.rgb = TAKE_FILL
    box.line.color.rgb = PURPLE
    box.line.width = Pt(1.5)
    box.shadow.inherit = False
    textbox(slide, L + 0.3, y0 + 0.15, FW - 4.6, h - 0.3, [
        ("**Takeaway.** Modern LLMs train on hundreds of tokens per parameter, far past the point where "
         "Parallel’s quality edge disappears, while its speed gain matters mainly in multi-GPU inference. "
         "A small but consistent quality cost against a setting-dependent speed gain is plausibly "
         "**one reason** most models returned to Serial blocks.", {"size": 18, "space_after": 0}),
    ], anchor=MSO_ANCHOR.MIDDLE)
    qr = qr_png()
    slide.shapes.add_picture(str(qr), Cm(L + FW - 3.15), Cm(y0 + 0.25), Cm(2.4), Cm(2.4))
    textbox(slide, L + FW - 4.2, y0 + 2.6, 4.2, 0.7, [("Code & data", {"size": 11, "color": MUTED,
                                                                        "align": PP_ALIGN.CENTER})])

    out = ROOT / "poster/poster.pptx"
    prs.save(str(out))
    print("wrote", out)


if __name__ == "__main__":
    main()
