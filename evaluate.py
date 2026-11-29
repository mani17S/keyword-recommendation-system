"""Train on the Inspec train split and report Precision / Recall / F1 on the test split."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from keyrec import Recommender, candidates, gold, load, norm, top_k

OUT = Path(__file__).parent / "results"


def evaluate(rec, docs, ks=(5, 10)):
    totals = {m: {k: np.zeros(3) for k in ks} for m in rec.METHODS}
    for d in docs:
        truth, found = gold(d), candidates(d["document"])
        for m in rec.METHODS:
            scores = rec.scores(d["document"], found, m)
            for k in ks:
                pred = [norm(p) for p in top_k(scores, found, k)]
                hits = len(set(pred) & truth)
                p, r = hits / k, hits / max(len(truth), 1)
                totals[m][k] += (p, r, 2 * p * r / (p + r) if hits else 0)
    return {m: {k: dict(zip(("P", "R", "F1"), (v / len(docs) * 100).round(2).tolist()))
                for k, v in by_k.items()} for m, by_k in totals.items()}


def main():
    OUT.mkdir(exist_ok=True)
    train, test = load("train"), load("test")
    rec = Recommender().fit(train)
    results = evaluate(rec, test)

    lines = ["| Method | P@5 | R@5 | F1@5 | P@10 | R@10 | F1@10 |", "|---|---|---|---|---|---|---|"]
    for m, r in results.items():
        lines.append(f"| {m} | " + " | ".join(f"{r[k][x]:.2f}" for k in (5, 10) for x in ("P", "R", "F1")) + " |")
    table = "\n".join(lines)
    print(table)
    (OUT / "results.md").write_text(table + "\n", encoding="utf-8")
    (OUT / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    x = np.arange(len(rec.METHODS))
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=200)
    for offset, k, color in ((-0.2, 5, "#9DB4D0"), (0.2, 10, "#1F4E79")):
        bars = ax.bar(x + offset, [results[m][k]["F1"] for m in rec.METHODS], 0.4, label=f"F1@{k}", color=color)
        ax.bar_label(bars, fmt="%.1f", fontsize=9)
    ax.set_xticks(x, [m.replace(" (ours)", "\n(ours)") for m in rec.METHODS])
    ax.set_ylabel("F1 score (%)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "f1_chart.png")


if __name__ == "__main__":
    main()
