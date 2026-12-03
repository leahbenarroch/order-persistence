"""Charts for the extensions: hypothesis results and repricing shares.

Run after both test runs:  python -m analysis.ext_charts
"""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = pathlib.Path("results/extensions")


def main():
    p1 = json.loads((OUT / "phase1_test.json").read_text())
    p23 = json.loads((OUT / "phase23_test.json").read_text())
    plt.rcParams.update({"figure.dpi": 130, "font.size": 9})

    # hypotheses: point estimate with 98.33% (decision) and 95% intervals
    rows = [("H1  distance × chain reliability\n      vs distance (ΔIC, 5 s)", p1["H1"]),
            ("H2  reliable top of book\n      vs top of book (ΔIC, 5 s)", p23["H2"]),
            ("H3  fill model + effective queue\n      vs raw queue (ΔAUC, 5 s)", p23["H3"])]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for i, (label, r) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot(r["ci98_33"], [y, y], color="tab:blue", lw=6, alpha=0.35, solid_capstyle="butt")
        ax.plot(r["ci95"], [y, y], color="tab:blue", lw=2)
        ax.plot([r["diff"]], [y], "o", color="black")
        ax.text(max(r["ci98_33"][1], 0) + 0.001, y, f"  {r['diff']:+.4f}  ({r['verdict']})", va="center")
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_yticks(range(len(rows))[::-1]); ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlabel("difference (reliability version − baseline); thick bar = 98.33% CI, thin = 95%")
    ax.set_title("Pre-registered hypotheses on locked test days (Apr, May, Dec 2026)", fontsize=10)
    lo = min(r["ci98_33"][0] for _, r in rows)
    ax.set_xlim(lo - 0.003, 0.02)
    fig.tight_layout(); fig.savefig(OUT / "hypotheses.png"); plt.close(fig)

    # repricing shares
    val = json.loads((OUT / "phase1_val.json").read_text())["links"]
    links = {**val, **p1["links"]}
    days = sorted(links)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    x = range(len(days))
    ax.bar([i - 0.2 for i in x], [links[d]["linked_share"] for d in days], 0.4, label="linked to a replacement")
    ax.bar([i + 0.2 for i in x], [links[d]["placebo_linked_share"] for d in days], 0.4, label="placebo (1 s later)")
    ax.set_xticks(list(x)); ax.set_xticklabels(days, fontsize=8)
    ax.set_ylabel("share of never-filled cancellations")
    ax.set_title("Cancellations followed by a replacement within 10 ms", fontsize=10)
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(OUT / "repricing_share.png"); plt.close(fig)


if __name__ == "__main__":
    main()
