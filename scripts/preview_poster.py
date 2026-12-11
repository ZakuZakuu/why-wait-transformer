"""Approximate PNG preview of `poster/poster.pptx` for layout checks (no LibreOffice needed).

Draws filled rectangles, pictures and wrapped text with Liberation Sans (metric-compatible with
Arial), and reports text boxes whose content overflows their frame.

    uv run --with python-pptx python scripts/preview_poster.py
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.util import Emu

ROOT = Path(__file__).resolve().parents[1]
FONT_DIR = Path("/usr/share/fonts/truetype/liberation")
PX_PER_CM = 40  # 42 cm -> 1680 px


def font(size_pt: float, bold: bool, italic: bool):
    style = {(False, False): "Regular", (True, False): "Bold", (False, True): "Italic", (True, True): "BoldItalic"}
    px = size_pt / 72 * 2.54 * PX_PER_CM
    return ImageFont.truetype(str(FONT_DIR / f"LiberationSans-{style[bold, italic]}.ttf"), max(1, round(px)))


def px(emu) -> int:
    return round(Emu(emu).cm * PX_PER_CM)


def rgb(color, default=(25, 25, 25)):
    try:
        return tuple(color.rgb)
    except Exception:
        return default


def draw_text(draw, shape, report):
    tf = shape.text_frame
    x0 = px(shape.left) + px(tf.margin_left or Emu(91440))
    y = px(shape.top) + px(tf.margin_top or Emu(45720))
    width = px(shape.width) - px(tf.margin_left or Emu(91440)) - px(tf.margin_right or Emu(91440))
    lines_all = []
    for para in tf.paragraphs:
        runs = [r for r in para.runs if r.text]
        if not runs:
            continue
        ppr = para._p.pPr
        indent = px(int(ppr.get("marL"))) if ppr is not None and ppr.get("marL") else 0
        words = []
        for r in runs:
            f = r.font
            ft = font(f.size.pt if f.size else 18, bool(f.bold), bool(f.italic))
            for i, w in enumerate(r.text.replace("\t", " ").split(" ")):
                words.append((("" if i == 0 else " ") + w, ft, rgb(f.color)))
        line, lw, lines = [], 0, []
        for w, ft, col in words:
            wl = draw.textlength(w, font=ft)
            if line and lw + wl > width - indent:
                lines.append(line)
                w = w.lstrip()
                wl = draw.textlength(w, font=ft)
                line, lw = [], 0
            line.append((w, ft, col, wl))
            lw += wl
        lines.append(line)
        lh = max(ft.size for _, ft, _ in words) * 1.2
        space = (para.space_after.pt if para.space_after is not None else 0) / 72 * 2.54 * PX_PER_CM
        for k, ln in enumerate(lines):
            lines_all.append((ln, lh, indent if k else 0, para.alignment, space if k == len(lines) - 1 else 0))
    total = sum(lh + sp for _, lh, _, _, sp in lines_all)
    if total > px(shape.height) + 2:
        report.append(f"OVERFLOW {shape.name!r} at y={Emu(shape.top).cm:.1f}cm: text {total / PX_PER_CM:.1f}cm "
                      f"> box {Emu(shape.height).cm:.1f}cm :: {tf.text[:50]!r}")
    if tf.vertical_anchor is not None and int(tf.vertical_anchor) == 3:  # MIDDLE
        y += (px(shape.height) - total) / 2
    for ln, lh, ind, align, sp in lines_all:
        lw = sum(w for *_, w in ln)
        x = x0 + ind
        if align is not None and int(align) == 2:  # CENTER
            x = x0 + (width - lw) / 2
        for w, ft, col, wl in ln:
            draw.text((x, y), w, font=ft, fill=col)
            x += wl
        y += lh + sp


def main() -> None:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "poster/poster.pptx"
    prs = Presentation(str(src))
    img = Image.new("RGB", (px(prs.slide_width), px(prs.slide_height)), "white")
    draw = ImageDraw.Draw(img)
    report: list[str] = []
    for shape in prs.slides[0].shapes:
        box = (px(shape.left), px(shape.top), px(shape.left) + px(shape.width), px(shape.top) + px(shape.height))
        if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
            pic = Image.open(io.BytesIO(shape.image.blob)).convert("RGBA").resize((box[2] - box[0], box[3] - box[1]))
            img.paste(pic, box[:2], pic)
            continue
        try:
            fill = tuple(shape.fill.fore_color.rgb) if shape.fill.type == 1 else None
        except Exception:
            fill = None
        try:
            line = tuple(shape.line.color.rgb) if shape.line.fill.type == 1 else None
        except Exception:
            line = None
        if fill or line:
            draw.rectangle(box, fill=fill, outline=line, width=2 if line else 0)
        if shape.has_text_frame and shape.text_frame.text.strip():
            draw_text(draw, shape, report)
    out = src.with_name(src.stem + "_preview.png")
    img.save(out)
    print("wrote", out)
    print("\n".join(report) or "no overflow")


if __name__ == "__main__":
    main()
