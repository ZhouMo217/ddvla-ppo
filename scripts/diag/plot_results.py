"""Rebuild the README figures and CSV tables from a finished run's ``runs/`` artifacts.

The full run directories (checkpoints, logs) are not in git; this script reads
``metrics.log`` (RLinf's per-step console table) and the per-checkpoint
``runs/eval/*/summary.json`` files and writes:

- ``results/figures/spatial_ppo_curves_{light,dark}.png`` (+ light ``.svg``)
- ``results/figures/start_vs_final_{light,dark}.png`` (+ light ``.svg``)
- ``results/data/*.csv``

Usage (environment B, the only one with matplotlib):

    RLinf/.venv/bin/python scripts/diag/plot_results.py
"""

import csv
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"
OUT_FIG = ROOT / "results" / "figures"
OUT_DATA = ROOT / "results" / "data"

WEAK = "libero_spatial_ppo_ddvla-20261111-054323"
GOOD = "libero_spatial_ppo_ddvla-20261110-124056"

DPI = 200
PX = 72.0 / DPI  # one screen pixel in points, so mark specs stay in pixels

TOKENS = {
    "light": {
        "surface": "#fcfcfb",
        "ink": "#0b0b0b",
        "ink2": "#52514e",
        "muted": "#898781",
        "grid": "#e1e0d9",
        "axis": "#c3c2b7",
        "series": ["#2a78d6", "#eb6834"],  # categorical slots 1-2 (validated pair)
        "start": "#86b6ef",  # blue 250, the lighter shade of the same hue
        "connector": "#b7b6ae",
    },
    "dark": {
        "surface": "#1a1a19",
        "ink": "#f0efec",
        "ink2": "#c3c2b7",
        "muted": "#898781",
        "grid": "#2c2c2a",
        "axis": "#383835",
        "series": ["#3987e5", "#d95926"],
        "start": "#184f95",
        "connector": "#4a4a44",
    },
}


def parse_metrics(path: Path) -> list[dict]:
    """One row per RLinf step block: step, online success_once, KL/ratio/lr diagnostics."""
    rows = []
    for block in path.read_text(errors="ignore").split("╭")[1:]:
        header = re.search(r"Global Step:\s*(\d+)/(\d+)", block)
        if header is None:
            continue
        fields = dict(re.findall(r"([A-Za-z_][\w/]*)=([-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)", block))
        row = {"step": int(header.group(1))}
        for name in ("success_once", "episode_len", "actor/ratio_abs", "actor/approx_kl", "actor/lr"):
            key = name.split("/")[-1]
            row[key] = round(float(fields[name]), 6) if name in fields else float("nan")
        rows.append(row)
    return rows


def parse_eval(summary: Path) -> dict:
    data = json.loads(summary.read_text())
    suite = next(iter(data["suites"].values()))
    return {
        "success_rate": float(suite["success_rate"]),
        "episodes": int(suite["episodes"]),
        "successes": int(suite["successes"]),
        "per_task": suite.get("per_task", {}),
    }


def eval_series(run: str) -> list[tuple[int, float]]:
    points = []
    for summary in RUNS.glob(f"eval/{run}-step*/summary.json"):
        step = int(re.search(r"-step(\d+)$", summary.parent.name).group(1))
        points.append((step, parse_eval(summary)["success_rate"] * 100))
    return sorted(points)


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def style(ax, tokens, xlabel, ylabel):
    ax.set_facecolor(tokens["surface"])
    ax.set_xlabel(xlabel, color=tokens["ink2"], fontsize=9)
    ax.set_ylabel(ylabel, color=tokens["ink2"], fontsize=9)
    ax.tick_params(colors=tokens["muted"], labelsize=8, length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(tokens["axis"])
        ax.spines[side].set_linewidth(1 * PX)
    ax.grid(axis="y", color=tokens["grid"], linewidth=1 * PX, linestyle="-")
    ax.set_axisbelow(True)


def curves(tokens: dict, mode: str) -> None:
    weak_evals = eval_series(WEAK)
    good_evals = eval_series(GOOD)
    metrics = parse_metrics(RUNS / WEAK / "metrics.log")
    write_csv(
        OUT_DATA / "weak_start_96ep_metrics.csv",
        metrics,
        ["step", "success_once", "episode_len", "ratio_abs", "approx_kl", "lr"],
    )
    write_csv(
        OUT_DATA / "eval_checkpoints.csv",
        [
            {"run": "weak_start_96ep", "epoch": s, "success_rate": round(r / 100, 4)}
            for s, r in weak_evals
        ]
        + [{"run": "good_start_to32", "epoch": s, "success_rate": round(r / 100, 4)} for s, r in good_evals],
        ["run", "epoch", "success_rate"],
    )

    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=DPI)
    fig.patch.set_facecolor(tokens["surface"])
    style(ax, tokens, "Epoch (one RL step = 64 envs x 8 rounds)", "LIBERO-Spatial success rate (%)")

    for evals, color, label in zip(
        (weak_evals, good_evals),
        tokens["series"],
        ("E0 5k start (84%), 96 epochs", "E0 50k start (97%), to epoch 32"),
    ):
        ax.plot(
            [point[0] for point in evals],
            [point[1] for point in evals],
            color=color,
            linewidth=2 * PX,
            solid_capstyle="round",
            marker="o",
            markersize=8 * PX,
            markeredgecolor=tokens["surface"],
            markeredgewidth=2 * PX,
            label=label,
            zorder=3,
        )

    for value, label, y in ((84.2, "E0 5k SFT 84.2%", 84.2), (96.8, "E0 50k SFT 96.8%", 96.8)):
        ax.axhline(y, color=tokens["muted"], linewidth=1 * PX, linestyle=(0, (4, 4)), zorder=1)
        ax.annotate(
            label,
            xy=(0, y),
            xytext=(2, 2),
            textcoords="offset points",
            color=tokens["muted"],
            fontsize=8,
            va="bottom",
            ha="left",
        )

    peak_step, peak_rate = max(weak_evals, key=lambda point: point[1])
    ax.annotate(
        f"{peak_rate:.1f}%",
        xy=(peak_step, peak_rate),
        xytext=(0, 7),
        textcoords="offset points",
        color=tokens["ink"],
        fontsize=9,
        fontweight="semibold",
        ha="center",
    )
    ax.annotate(
        f"{good_evals[-1][1]:.1f}%",
        xy=good_evals[-1],
        xytext=(4, 8),
        textcoords="offset points",
        color=tokens["ink"],
        fontsize=9,
        ha="left",
    )

    ax.set_xlim(0, 100)
    ax.set_ylim(80, 101.5)
    ax.set_yticks([80, 85, 90, 95, 100])
    ax.set_xticks([0, 16, 32, 48, 64, 80, 96])
    ax.set_yticklabels([f"{t}%" for t in [80, 85, 90, 95, 100]])
    legend = ax.legend(
        loc="lower right",
        frameon=False,
        fontsize=8,
        labelcolor=tokens["ink2"],
        handlelength=1.6,
        borderaxespad=0.6,
    )
    for handle in legend.legend_handles:
        handle.set_linewidth(2 * PX)
        handle.set_markersize(5 * PX)
    fig.tight_layout()
    for suffix in ("png", "svg") if mode == "light" else ("png",):
        fig.savefig(OUT_FIG / f"spatial_ppo_curves_{mode}.{suffix}", facecolor=tokens["surface"])
    plt.close(fig)


def start_vs_final(tokens: dict, mode: str) -> None:
    rows = [
        ("E0 5k → run3, 48 ep (bf16)", 84.1, 97.3),
        ("E0 50k → 32 ep (fp16)", 96.8, 99.0),
        ("E0 5k → 96 ep (fp16)", 84.2, 99.8),
    ]
    write_csv(
        OUT_DATA / "start_vs_final.csv",
        [{"run": name, "start": start, "final": final} for name, start, final in rows],
        ["run", "start", "final"],
    )

    fig, ax = plt.subplots(figsize=(7.2, 2.8), dpi=DPI)
    fig.patch.set_facecolor(tokens["surface"])
    style(ax, tokens, "LIBERO-Spatial success rate (%)", "")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=tokens["grid"], linewidth=1 * PX, linestyle="-")

    ys = list(range(len(rows)))
    for y, (name, start, final) in zip(ys, rows):
        ax.plot(
            [start, final],
            [y, y],
            color=tokens["connector"],
            linewidth=2 * PX,
            solid_capstyle="round",
            zorder=1,
        )
        ax.plot(
            start,
            y,
            marker="o",
            markersize=8 * PX,
            color=tokens["start"],
            markeredgecolor=tokens["surface"],
            markeredgewidth=2 * PX,
            zorder=2,
        )
        ax.plot(
            final,
            y,
            marker="o",
            markersize=8 * PX,
            color=tokens["series"][0],
            markeredgecolor=tokens["surface"],
            markeredgewidth=2 * PX,
            zorder=3,
        )
        ax.annotate(f"{start:.1f}", xy=(start, y), xytext=(-6, 0), textcoords="offset points",
                    ha="right", va="center", color=tokens["ink2"], fontsize=8)
        ax.annotate(f"{final:.1f}", xy=(final, y), xytext=(6, 0), textcoords="offset points",
                    ha="left", va="center", color=tokens["ink"], fontsize=9, fontweight="semibold")

    ax.set_yticks(ys)
    ax.set_yticklabels([row[0] for row in rows], color=tokens["ink2"], fontsize=9)
    ax.set_xlim(80, 101.5)
    ax.set_xticks([80, 85, 90, 95, 100])
    ax.set_xticklabels([f"{t}%" for t in [80, 85, 90, 95, 100]])
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", markersize=5 * PX, color=tokens["start"], label="RL start (SFT checkpoint)"),
        plt.Line2D([], [], marker="o", linestyle="", markersize=5 * PX, color=tokens["series"][0], label="final policy"),
    ]
    ax.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01, 1.0, 0.2),
        ncol=2,
        frameon=False,
        fontsize=8,
        labelcolor=tokens["ink2"],
        borderaxespad=0.0,
        handletextpad=0.4,
    )
    fig.tight_layout()
    for suffix in ("png", "svg") if mode == "light" else ("png",):
        fig.savefig(OUT_FIG / f"start_vs_final_{mode}.{suffix}", facecolor=tokens["surface"])
    plt.close(fig)


def main() -> None:
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    OUT_DATA.mkdir(parents=True, exist_ok=True)
    for mode, tokens in TOKENS.items():
        curves(tokens, mode)
        start_vs_final(tokens, mode)
    print(f"wrote {OUT_FIG} and {OUT_DATA}")


if __name__ == "__main__":
    main()
