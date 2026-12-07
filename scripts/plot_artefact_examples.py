"""Appendix figures: the XAI artefacts of two test jets, one figure each.

Reads only the exported artefacts (scripts/export_artefact_example.py):

    figures/artefact_example_top/artefact.json   (a) top jet
    figures/artefact_example_qcd/artefact.json   (b) QCD jet

and shows, per observable (Decision and Adequacy go in the caption):

  Contributions  one diverging bar per observable, centred on zero: right
                 (blue) pushes towards the predicted class, left (orange)
                 towards the alternative; same axis in both figures
  Value          the measured value, with units
  Rarity         the percentile of the value within the alternative class, and
                 the rarity min(pct, 100 - pct)

The observables keep the artefact's order (decreasing |phi|). Every number is
the artefact's own, unchanged.

    python scripts/plot_artefact_examples.py [--out-dir figures]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]

LABEL = {
    "m": r"$m$", "m_SD": r"$m_{\mathrm{SD}}$", "pT": r"$p_T$", "n_const": r"$n_{\mathrm{const}}$",
    "tau21": r"$\tau_{21}$", "tau32": r"$\tau_{32}$",
    "C2_double_b1": r"$C_2$", "D2_double_b1": r"$D_2$", "C3_double_b1": r"$C_3$", "N3_b1": r"$N_3$",
}
UNIT = {"m": "GeV", "m_SD": "GeV", "pT": "GeV"}
CLASS = {"top": "top", "qcd": "QCD"}

TOWARDS, AGAINST = "#0072B2", "#D55E00"          # Okabe-Ito blue / vermillion
INK, MUTED = "#1A1A1A", "#5A5A5A"


def signed(x: float) -> str:
    """+0.43 / \u22120.30, with a true minus sign."""
    return f"{x:+.2f}".replace("-", "\u2212")


def value_text(name: str, value: float) -> str:
    if name == "n_const":
        return f"{value:.0f}"
    unit = UNIT.get(name)
    return f"{value:g}" + (f" {unit}" if unit else "")


def draw(art: dict, xlim, path: Path) -> None:
    """One artefact: a three-column table (name and value | contribution bars |
    percentile and rarity) on one shared y axis, so every row lines up."""
    dec, alt = CLASS[art["decision"]], CLASS[art["other_class"]]
    feats = art["features"]
    n = len(feats)
    fig = plt.figure(figsize=(3.6, 2.9))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.55, 2.5, 1.25], wspace=0.0,
                          left=0.02, right=0.98, top=0.99, bottom=0.12)
    axl, axb, axr = (fig.add_subplot(gs[c]) for c in range(3))
    for ax in (axl, axb, axr):
        ax.set_ylim(n - 0.5, -1.3)            # row -1 holds the column headers
        ax.set_yticks([])
    for ax in (axl, axr):
        ax.set_xlim(0, 1)
        ax.axis("off")

    head = dict(fontsize=7, weight="bold", color=INK, va="center")
    axl.text(0.0, -1, "Obs.", ha="left", **head)
    axl.text(0.86, -1, "Value", ha="right", **head)
    axb.text(0.5, -1, r"Contribution $\varphi_k$", ha="center", transform=axb.get_yaxis_transform(), **head)
    axr.text(0.48, -1, f"Pct. in {alt}", ha="right", **head)
    axr.text(1.0, -1, "Rarity", ha="right", **head)
    axr.text(1.0, -0.62, "(%)", ha="right", fontsize=6.5, color=MUTED, va="center")
    axr.text(0.48, -0.62, "(%)", ha="right", fontsize=6.5, color=MUTED, va="center")

    pad = 0.03 * (xlim[1] - xlim[0])
    for k, f in enumerate(feats):
        axl.text(0.0, k, LABEL.get(f["name"], f["name"]), ha="left", va="center", fontsize=8, color=INK)
        axl.text(0.86, k, value_text(f["name"], f["value"]), ha="right", va="center", fontsize=7.5, color=INK)
        axr.text(0.48, k, f"{f['pct']:.2f}", ha="right", va="center", fontsize=7.5, color=INK)
        axr.text(1.0, k, f"{f['rarity']:.2f}", ha="right", va="center", fontsize=7.5, color=INK)
        phi = f["phi"]
        axb.barh(k, phi, height=0.62, color=TOWARDS if phi >= 0 else AGAINST, linewidth=0)
        axb.text(phi + (pad if phi >= 0 else -pad), k, signed(phi), ha="left" if phi >= 0 else "right",
                 va="center", fontsize=6.8, color=INK)

    axb.set_xlim(*xlim)
    axb.axvline(0, color=INK, linewidth=0.7, ymin=0, ymax=n / (n + 0.8))
    axb.tick_params(axis="x", labelsize=6.5, length=2, colors=MUTED, pad=1.5)
    axb.set_xlabel(f"$\\leftarrow$ {alt}     {dec} $\\rightarrow$", fontsize=7, color=MUTED, labelpad=1.5)
    for side in ("top", "right", "left"):
        axb.spines[side].set_visible(False)
    axb.spines["bottom"].set_color(MUTED)
    axb.spines["bottom"].set_linewidth(0.6)

    path.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=300)
    plt.close(fig)
    print(f"wrote {path}.pdf, {path}.png")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--top", type=Path, default=REPO / "figures/artefact_example_top/artefact.json")
    p.add_argument("--qcd", type=Path, default=REPO / "figures/artefact_example_qcd/artefact.json")
    p.add_argument("--out-dir", type=Path, default=REPO / "figures",
                   help="Writes artefact_top.{pdf,png} and artefact_qcd.{pdf,png} here")
    a = p.parse_args()

    top, qcd = json.loads(a.top.read_text()), json.loads(a.qcd.read_text())
    phis = [f["phi"] for art in (top, qcd) for f in art["features"]]
    # One x axis for both figures, with room for the value labels on each side.
    xlim = (min(min(phis), 0.0) - 1.2, max(phis) + 1.5)

    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "pdf.fonttype": 42})
    draw(top, xlim, a.out_dir / "artefact_top")
    draw(qcd, xlim, a.out_dir / "artefact_qcd")


if __name__ == "__main__":
    main()
