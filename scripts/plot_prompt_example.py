"""Figure: from structured prompt to verified, tagged narrative, for one jet.

Left, three excerpts of the prompt the generator actually sent (generation
instructions, the glossary entry of the leading observable, the artefact);
centre, the generation step; right, an excerpt of the narrative it returned.

Nothing shown is typed in by hand. The script

  * loads the narrative record (default: figures/prompt_example_run/, made by
    `python -m narrative.orchestrator --backend vertex --model gemini-3.5-flash
    --jets 134133 --out ...`);
  * checks that its artefact is identical to the exported example artefact,
    that re-rendering the prompt from the repository's prompt and glossary
    gives the hash the run recorded, and that the narrative passes the
    verifier against that artefact;
  * takes every excerpt as a slice of the rendered prompt or of the narrative,
    and stops if an excerpt is not found there verbatim (whitespace aside).

Omissions are marked in grey: [...] where text is left out, and a note where a
passage continues. The text is set in Latin Modern (the OpenType Computer
Modern shipped with TeX Live), converted once to TrueType so that the PDF
embeds it as Type 42; the mathematics in Computer Modern. Tags that carry a number are blue,
tags that carry a word are orange, opening and closing tag included; in the
artefact, the numbers the narrative quotes are blue and the `pct` that only
sets a word is orange.

    python scripts/plot_prompt_example.py [--out figures/prompt_example]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import yaml  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from narrative.generator import NarrativeGenerator, load_glossary  # noqa: E402
from narrative.verifier import verify  # noqa: E402

NUM, WORD = "#0072B2", "#D55E00"          # Okabe-Ito blue / vermillion, as the artefact figures
INK, MUTED, FILL = "#1A1A1A", "#5A5A5A", "#F3F3F3"
WORD_TAGS = re.compile(r"^(DEC|GQ|Q\d\d|S\d\d|D\d\d)$")
TAG = re.compile(r"\[([A-Z]+\d*)\](.*?)\[/\1\]")
ELL = "…"

LM_DIR = Path("/usr/share/texlive/texmf-dist/fonts/opentype/public/lm")
LM_FILES = ("lmroman10-regular", "lmroman10-bold", "lmroman10-italic", "lmmono10-regular")
FONT_CACHE = Path.home() / ".cache/llmnarrativetag/fonts"
SERIF, MONO_FAMILY = "Latin Modern Roman", "Latin Modern Mono"

MONO = dict(family=MONO_FAMILY, size=6.1)
PROSE = dict(family=SERIF, size=7.6)
EDIT = dict(family=SERIF, size=6.6, style="italic", color=MUTED)      # editorial marks


def otf_to_ttf(src: Path, dst: Path) -> None:
    """Convert a CFF OpenType font to TrueType outlines (fontTools' otf2ttf recipe),
    so matplotlib can embed it as Type 42 rather than Type 3."""
    from fontTools.pens.cu2quPen import Cu2QuPen
    from fontTools.pens.ttGlyphPen import TTGlyphPen
    from fontTools.ttLib import TTFont, newTable

    font = TTFont(str(src))
    order, glyphs = font.getGlyphOrder(), font.getGlyphSet()
    glyf = {}
    for name in order:
        pen = TTGlyphPen(glyphs)
        glyphs[name].draw(Cu2QuPen(pen, 1.0, reverse_direction=True))
        glyf[name] = pen.glyph()
    font["loca"] = newTable("loca")
    font["glyf"] = table = newTable("glyf")
    table.glyphOrder, table.glyphs = order, glyf
    del font["CFF "]
    if "VORG" in font:
        del font["VORG"]
    table.compile(font)
    font["maxp"] = maxp = newTable("maxp")
    maxp.tableVersion = 0x00010000
    for attr in ("maxZones", "maxTwilightPoints", "maxStorage", "maxFunctionDefs", "maxInstructionDefs",
                 "maxStackElements", "maxSizeOfInstructions", "maxComponentElements"):
        setattr(maxp, attr, 0)
    maxp.maxZones = 1
    maxp.compile(font)
    font["head"].indexToLocFormat = 0
    font["post"].formatType = 2.0
    font["post"].extraNames, font["post"].mapping = [], {}
    font["post"].glyphOrder = order
    font.sfntVersion = "\000\001\000\000"
    dst.parent.mkdir(parents=True, exist_ok=True)
    font.save(str(dst))


def use_latin_modern() -> None:
    from matplotlib import font_manager as fm

    for stem in LM_FILES:
        dst = FONT_CACHE / f"{stem}.ttf"
        if not dst.exists():
            src = LM_DIR / f"{stem}.otf"
            if not src.exists():
                raise SystemExit(f"Latin Modern not found at {src} (TeX Live's lm package)")
            otf_to_ttf(src, dst)
        fm.fontManager.addfont(str(dst))


# -- provenance -------------------------------------------------------------

def norm(s: str) -> str:
    return " ".join(s.split())


def must_contain(source: str, excerpt: str, what: str) -> str:
    if norm(excerpt) not in norm(source):
        raise SystemExit(f"{what} excerpt not found verbatim: {excerpt!r}")
    return excerpt


def load(run: Path, artefact_path: Path, cfg_path: Path):
    rec = json.loads(run.read_text().splitlines()[0])
    art = json.loads(artefact_path.read_text())
    if rec["artefact"] != art:
        raise SystemExit("the narrated artefact differs from the exported example artefact")
    cfg = yaml.safe_load(cfg_path.read_text())
    gpath = REPO / cfg["glossary"]["path"]
    prompt = REPO / cfg["prompt"]["path"]
    if rec["prompt_id"] == "top-v17":
        prompt = REPO / "narrative/prompts/prompt_top_v17.yaml"
    gen = NarrativeGenerator(prompt,
                             load_glossary(gpath, require_reviewed=bool(cfg["glossary"]["require_reviewed"])), None)
    if gen.prompt_id != rec["prompt_id"] or gen.prompt_hash(art) != rec["prompt_hash"]:
        raise SystemExit("the repository's prompt and glossary do not reproduce the prompt of the run")
    rep = verify(rec["narrative"], art, glossary=gen.glossary, prompt_id=rec["prompt_id"])
    if not rep.ok:
        raise SystemExit(f"the narrative does not pass verification: {rep}")
    return rec, art, gen.render(art), rep


# -- rich text with wrapping ------------------------------------------------

def tokens_from_tagged(text: str, base: dict):
    """Words and tags of a tagged string, as (text, style, space_before)."""
    out, pos = [], 0
    for m in TAG.finditer(text):
        for i, w in enumerate(text[pos:m.start()].split(" ")):
            if w:
                out.append((w, base, i > 0 or (pos > 0 and text[pos - 1] == " ") or not out))
        colour = WORD if WORD_TAGS.match(m.group(1)) else NUM
        sp = m.start() == 0 or text[m.start() - 1] == " "
        out.append((m.group(0), dict(MONO, color=colour, size=base["size"] - 0.6), sp))
        pos = m.end()
    for i, w in enumerate(text[pos:].split(" ")):
        if w:
            out.append((w, base, i > 0 or (pos > 0 and text[pos - 1] == " ") or pos == 0))
    return out


def plain(text: str, style: dict):
    return [(w, style, True) for w in text.split(" ") if w]


class Writer:
    """Places tokens left to right in inches, wrapping at a right edge."""

    def __init__(self, fig, x0, x1, y, lead):
        self.fig, self.x0, self.x1, self.y, self.lead = fig, x0, x1, y, lead
        self.r = fig.canvas.get_renderer()
        self.space = {}

    def width(self, s, style):
        """Advance width in inches, from the font's layout (not the ink box)."""
        from matplotlib.font_manager import FontProperties

        prop = FontProperties(family=style["family"], size=style["size"], style=style.get("style", "normal"),
                              weight=style.get("weight", "normal"))
        w, _, _ = self.r.get_text_width_height_descent(s, prop, ismath=False)
        return w / self.fig.dpi

    def sp(self, style):
        key = (style["family"], style["size"], style.get("style"))
        if key not in self.space:
            self.space[key] = self.width("a a", style) - self.width("aa", style)
        return self.space[key]

    def para(self, toks, indent=0.0, hang=0.0, after=0.0):
        x = self.x0 + indent
        first = True
        for s, style, space in toks:
            w = self.width(s, style)
            gap = self.sp(style) if (space and not first) else 0.0
            if not first and x + gap + w > self.x1:
                self.y -= self.lead
                x, gap = self.x0 + indent + hang, 0.0
            x += gap
            st = {k: v for k, v in style.items() if k != "color"}
            self.fig.text(x, self.y, s, transform=self.fig.dpi_scale_trans, va="baseline",
                          color=style.get("color", INK), **st)
            x += w
            first = False
        self.y -= self.lead + after


def block(fig, x0, x1, ytop, ybot, label, note=""):
    fig.patches.append(FancyBboxPatch((x0, ybot), x1 - x0, ytop - ybot, boxstyle="round,pad=0,rounding_size=0.03",
                                      transform=fig.dpi_scale_trans, facecolor=FILL, edgecolor="none", zorder=-1))
    t = fig.text(x0 + 0.06, ytop - 0.115, label, transform=fig.dpi_scale_trans, fontsize=7.2, weight="bold",
                 family=SERIF, color=INK, va="baseline")
    if note:
        w = t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi
        fig.text(x0 + 0.06 + w + 0.06, ytop - 0.115, note, transform=fig.dpi_scale_trans, fontsize=6.4,
                 family=SERIF, style="italic", color=MUTED, va="baseline")


# -- the figure -------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path,
                   default=REPO / "figures/prompt_example_run/narrative_134133_gemini-3.5-flash.jsonl")
    p.add_argument("--artefact", type=Path, default=REPO / "figures/artefact_example_top/artefact.json")
    p.add_argument("--config", type=Path, default=REPO / "narrative/configs/narrative_top.yaml")
    p.add_argument("--model-label", default="Gemini 3.5 Flash")
    p.add_argument("--out", type=Path, default=REPO / "figures/prompt_example")
    a = p.parse_args()
    use_latin_modern()

    rec, art, prompt, rep = load(a.run, a.artefact, a.config)
    narrative = rec["narrative"]
    f1 = art["features"][0]
    assert f1["name"] == "m"

    def build(H):
        W = 7.0
        plt.rcParams.update({"mathtext.fontset": "cm", "pdf.fonttype": 42})
        fig = plt.figure(figsize=(W, H))
        fig.canvas.draw()

        m = MONO
        mono_num = dict(MONO, color=NUM)
        mono_word = dict(MONO, color=WORD)
        LX0, LX1 = 0.03, 3.30                 # left panel
        RX0, RX1 = 4.32, W - 0.03             # right panel
        pad, lead = 0.07, 0.098
        cut = [("[…]", EDIT, True)]
        n_more = {1: "one", 2: "two", 9: "nine"}.get(len(art["features"]) - 1, str(len(art["features"]) - 1))

        # Left: generation instructions -------------------------------------
        top = H - 0.03
        y_ins = top
        ins = [
            (plain(must_contain(prompt, "Write a short narrative covering, in this order:", "prompt"), m) + cut, 0, 0),
            (plain(must_contain(prompt, "Every number from the artefact MUST be wrapped in a tag, which wraps ONLY the "
                                        "number:", "prompt"), m), 0, 0),
        ]
        rows = [("[Z]number[/Z]", NUM, "score_tagger"),
                ("[V01]number[/V01]", NUM, "value of the observable whose `i` is 1"),
                ("[Q01]word[/Q01]", WORD, "how unusual that rarity is")]
        for tag, colour, desc in rows:
            must_contain(prompt, tag + " " + desc, "prompt")
        qrule = ["2 or less         -> extreme", "above 2, up to 10 -> unusual", "above 10          -> ordinary"]
        for piece in qrule:
            must_contain(prompt, piece, "prompt")
        must_contain(prompt, "[Q<i>] from `rarity`", "prompt")
        guard = must_contain(prompt, "Report, do not compute. No sums, ratios, or numeric comparisons.", "prompt")

        # sizes are fixed by the content; draw with a writer, then the fill behind
        wr = Writer(fig, LX0 + pad, LX1 - pad, y_ins - 0.25, lead)
        for toks, ind, hang in ins:
            wr.para(toks, ind, hang)
        for tag, colour, desc in rows:
            wr.para([(tag, dict(MONO, color=colour), False)] + plain(desc, m), indent=0.12, hang=0.6)
        wr.para([("[…]", EDIT, False)], indent=0.12)
        wr.para([("[Q<i>]", mono_word, False), ("from", m, True), ("`rarity`", m, True)])
        for piece in qrule:
            wr.para([(piece.replace(" ", "\u00a0"), m, False)], indent=0.12)
        wr.para(plain("- " + guard, m) + cut, hang=0.12)
        y_ins_bot = wr.y + lead - 0.06
        block(fig, LX0, LX1, y_ins, y_ins_bot, "Generation instructions")

        # Left: glossary --------------------------------------------------------
        y_gl = y_ins_bot - 0.05
        gl = must_contain(prompt, "- `m` (jet mass, GeV): Ungroomed jet mass. The invariant mass of the whole jet. "
                                  "A hadronically decaying top quark deposits its decay products in one jet, so the "
                                  "mass concentrates near the top mass;", "glossary")
        wr = Writer(fig, LX0 + pad, LX1 - pad, y_gl - 0.25, lead)
        wr.para(plain(gl, m) + cut, hang=0.12)
        wr.para(plain(f"[the entries of the other {n_more} observables follow]", EDIT))
        y_gl_bot = wr.y + lead - 0.06
        block(fig, LX0, LX1, y_gl, y_gl_bot, "Domain glossary (excerpt)")

        # Left: artefact --------------------------------------------------------
        y_ar = y_gl_bot - 0.05
        for key in ("decision", "other_class"):
            must_contain(prompt, f'"{key}": "{art[key]}"', "artefact")
        for key in ("score_tagger", "score_pct"):
            must_contain(prompt, f'"{key}": {art[key]}', "artefact")
        for key in ("i", "name"):
            must_contain(prompt, f'"{key}": "{f1[key]}"', "artefact")
        for key in ("value", "phi", "pct", "rarity"):
            must_contain(prompt, f'"{key}": {f1[key]}', "artefact")
        wr = Writer(fig, LX0 + pad, LX1 - pad, y_ar - 0.25, lead)
        kv = lambda k, v, st=m: [(f'"{k}":', m, True), (v, st, True)]  # noqa: E731
        wr.para([("{", m, False)] + kv("decision", f'"{art["decision"]}",') + kv("other_class", f'"{art["other_class"]}",'))
        wr.para(kv("score_tagger", f'{art["score_tagger"]}', mono_num) + [(",", m, False)]
                + kv("score_pct", f'{art["score_pct"]}', mono_num) + [(",", m, False), (ELL, dict(m, color=MUTED), True)], indent=0.06)
        wr.para([('"features":', m, False), ("[", m, True)], indent=0.06)
        wr.para([("{", m, False)] + kv("i", f'"{f1["i"]}",') + kv("name", f'"{f1["name"]}",')
                + kv("value", f'{f1["value"]}', mono_num) + [(",", m, False)], indent=0.12)
        wr.para(kv("phi", f'{f1["phi"]}', mono_num) + [(",", m, False)] + kv("pct", f'{f1["pct"]}', mono_word)
                + [(",", m, False)] + kv("rarity", f'{f1["rarity"]}', mono_num) + [("},", m, False)], indent=0.18)
        wr.para([(ELL, dict(m, color=MUTED), False), ("]", m, True), ("}", m, False)], indent=0.12)
        wr.para(plain(f"[the other {n_more} observables, each with the same six fields]", EDIT))
        y_ar_bot = wr.y + lead - 0.06
        block(fig, LX0, LX1, y_ar, y_ar_bot, "XAI artefact (abbreviated)")

        # Right: narrative --------------------------------------------------
        paras = narrative.split("\n\n")
        s1 = paras[0].split(". ")
        intro = must_contain(narrative, ". ".join(s1[:2]) + ".", "narrative")
        lead_par = must_contain(narrative, paras[1].strip(), "narrative")
        wr = Writer(fig, RX0 + pad, RX1 - pad, top - 0.28, 0.125)
        wr.para(tokens_from_tagged(intro, PROSE) + cut, after=0.05)
        wr.para(tokens_from_tagged(lead_par, PROSE), after=0.05)
        wr.para(plain(f"[the narrative continues with the other {n_more} observables, in order of contribution]",
                      EDIT))
        y_nar_bot = wr.y + 0.125 - 0.06
        block(fig, RX0, RX1, top, y_nar_bot, "Tagged narrative",
              f"verified: {rep.tags_found}/{rep.tags_required} tags, "
              f"{'first attempt' if len(rec['attempts']) == 1 else str(len(rec['attempts'])) + ' attempts'}")
        lx = RX0 + 0.06
        ly = y_nar_bot - 0.14
        for label, colour in (("[number tag]", NUM), ("[word tag]", WORD)):
            t = fig.text(lx, ly, label, transform=fig.dpi_scale_trans, color=colour, va="baseline", **MONO)
            lx += t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi + 0.15

        # Centre: generation -------------------------------------------------------
        left_mid = (y_ins + y_ar_bot) / 2
        cx0, cx1 = LX1 + 0.12, RX0 - 0.12
        bh = 0.34
        fig.patches.append(FancyBboxPatch((cx0, left_mid - bh / 2), cx1 - cx0, bh,
                                          boxstyle="round,pad=0,rounding_size=0.05", transform=fig.dpi_scale_trans,
                                          facecolor="white", edgecolor=INK, linewidth=0.8))
        fig.text((cx0 + cx1) / 2, left_mid, "Generate\nexplanation", transform=fig.dpi_scale_trans,
                 ha="center", va="center", family=SERIF, size=7.2, weight="bold", color=INK, linespacing=1.1)
        fig.text((cx0 + cx1) / 2, left_mid - bh / 2 - 0.16, f"with\n{a.model_label}", transform=fig.dpi_scale_trans,
                 ha="center", va="center", family=SERIF, size=6.2, color=MUTED, linespacing=1.05)
        for xa, xb in ((LX1 + 0.01, cx0 - 0.01), (cx1 + 0.01, RX0 - 0.01)):
            fig.patches.append(FancyArrowPatch((xa, left_mid), (xb, left_mid), transform=fig.dpi_scale_trans,
                                               arrowstyle="-|>", mutation_scale=7, color=INK, linewidth=0.8))

        return fig, min(y_ar_bot, ly)

    fig, bottom = build(3.2)
    plt.close(fig)
    fig, bottom = build(3.2 - bottom + 0.03)
    if abs(bottom - 0.03) > 1e-6:
        raise SystemExit(f"layout did not settle (bottom at {bottom:.3f} in)")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(a.out.with_suffix(f".{ext}"), dpi=300)
    print(f"jet {art['jet_id']}, prompt {rec['prompt_id']} ({rec['prompt_hash']}), {rep}")
    print(f"figure {fig.get_figwidth():.2f} x {fig.get_figheight():.2f} in")
    print(f"wrote {a.out}.pdf, {a.out}.png")


if __name__ == "__main__":
    main()
