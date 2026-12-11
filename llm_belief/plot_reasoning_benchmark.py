"""Plot reasoning benchmark time against overall accuracy."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("summary", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    data = json.loads(args.summary.read_text())
    colors = {"low": "#2a9d8f", "medium": "#e9c46a", "high": "#e76f51"}
    markers = {512: "o", 1024: "s"}
    minutes_values = [run["elapsed_seconds"] / 60 for run in data["runs"]]
    accuracy_values = [run["overall_accuracy"] * 100 for run in data["runs"]]

    fig, ax = plt.subplots(figsize=(9, 6))
    for run in data["runs"]:
        effort = run["reasoning_effort"]
        max_tokens = run["max_tokens"]
        minutes = run["elapsed_seconds"] / 60
        accuracy = run["overall_accuracy"] * 100
        ax.scatter(
            minutes,
            accuracy,
            color=colors[effort],
            marker=markers[max_tokens],
            s=90,
        )
        offset = (6, 8) if max_tokens == 1024 else (6, -16)
        ax.annotate(
            f"{effort}, {max_tokens}\n{accuracy:.2f}%",
            (minutes, accuracy),
            xytext=offset,
            textcoords="offset points",
            fontsize=9,
        )

    effort_legend = [
        Line2D(
            [0], [0], marker="o", linestyle="", color=colors[effort], label=effort
        )
        for effort in ("low", "medium", "high")
    ]
    token_legend = [
        Line2D(
            [0],
            [0],
            marker=markers[max_tokens],
            linestyle="",
            color="black",
            label=f"max_tokens={max_tokens}",
        )
        for max_tokens in (512, 1024)
    ]
    first_legend = ax.legend(
        handles=effort_legend,
        title="Reasoning",
        loc="upper left",
        bbox_to_anchor=(1.01, 1),
    )
    ax.add_artist(first_legend)
    ax.legend(
        handles=token_legend,
        title="Token limit",
        loc="upper left",
        bbox_to_anchor=(1.01, 0.7),
    )

    context = ", ".join(data.get("context", []))
    ax.set_title(f"{data['model']} ({context})")
    ax.set_xlabel("Elapsed time (minutes)")
    ax.set_ylabel("Overall accuracy (%)")
    ax.set_xlim(min(minutes_values) - 1, max(minutes_values) + 2)
    ax.set_ylim(min(accuracy_values) - 4, max(accuracy_values) + 3)
    ax.grid(alpha=0.25)
    fig.tight_layout()

    output = args.output or args.summary.with_suffix(".png")
    fig.savefig(output, dpi=200)
    print(f"plot={output}")


if __name__ == "__main__":
    main()
