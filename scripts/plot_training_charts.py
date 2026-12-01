"""Generate publication-quality training and benchmark charts for Pocket-R1.

Reads logs from `reports/`:
  - reports/exp1b_sft_fim/trainer_state.json
  - reports/exp4_grpo_hybrid/grpo_metrics.jsonl
  - reports/exp5_coevolution/grpo_metrics.jsonl
  - reports/*/summary.json

Outputs 300-DPI PNG figures into `reports/figures/`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# Global publication styling
plt.rcParams.update(
    {
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FAFBFD",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "legend.frameon": True,
        "legend.facecolor": "#FFFFFF",
        "legend.edgecolor": "#CBD5E1",
        "legend.fontsize": 9.5,
    }
)


def moving_average(values: list[float], window: int = 7) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if len(arr) < window:
        return arr
    out = np.empty_like(arr)
    for i in range(len(arr)):
        start = max(0, i - window + 1)
        out[i] = float(np.mean(arr[start : i + 1]))
    return out


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def plot_sft_curves(trainer_state_path: Path, out_path: Path) -> None:
    data = json.loads(trainer_state_path.read_text(encoding="utf-8"))
    history = data.get("log_history", [])

    train_steps, train_loss, lrs, grad_norms = [], [], [], []
    eval_steps, eval_loss = [], []

    for row in history:
        if "loss" in row:
            train_steps.append(row["step"])
            train_loss.append(row["loss"])
            lrs.append(row["learning_rate"])
            grad_norms.append(row["grad_norm"])
        if "eval_loss" in row:
            eval_steps.append(row["step"])
            eval_loss.append(row["eval_loss"])

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=300)
    fig.suptitle(
        "Phase 2: Cold-Start SFT + FIM Training Dynamics (Qwen3-4B QLoRA, 2 Epochs)",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )

    # Panel 1: Train & Eval Loss (log scale to show both initial drop & convergence clearly)
    ax = axes[0]
    ax.plot(
        train_steps,
        train_loss,
        color="#2563EB",
        linewidth=2.2,
        marker="o",
        markersize=4.5,
        label="Train Loss",
    )
    ax.plot(
        eval_steps,
        eval_loss,
        color="#DC2626",
        linewidth=2.2,
        linestyle="--",
        marker="s",
        markersize=7,
        label="Eval Loss",
        zorder=5,
    )
    ax.set_yscale("log")
    ax.set_title("(a) Training & Validation Loss (Log Scale)")
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Cross-Entropy Loss (log)")
    ax.legend(loc="upper right")
    # Annotate start & final values
    ax.annotate(
        f"Start: {train_loss[0]:.3f}",
        xy=(train_steps[0], train_loss[0]),
        xytext=(train_steps[0] + 45, train_loss[0] * 0.75),
        arrowprops={"arrowstyle": "->", "color": "#475569", "lw": 1.0},
        fontsize=9,
        color="#1E293B",
    )
    ax.annotate(
        f"Final Train: {train_loss[-1]:.4f}\nFinal Eval: {eval_loss[-1]:.4f}",
        xy=(eval_steps[-1], eval_loss[-1]),
        xytext=(eval_steps[-1] - 210, eval_loss[-1] * 2.4),
        arrowprops={"arrowstyle": "->", "color": "#DC2626", "lw": 1.0},
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.3", "fc": "#FFF1F2", "ec": "#FCA5A5"},
        color="#991B1B",
    )

    # Panel 2: Cosine Learning Rate Schedule
    ax = axes[1]
    lrs_scaled = [lr * 1e4 for lr in lrs]
    ax.plot(
        train_steps,
        lrs_scaled,
        color="#059669",
        linewidth=2.4,
        marker="o",
        markersize=4,
        label="Cosine LR",
    )
    ax.fill_between(train_steps, 0, lrs_scaled, color="#10B981", alpha=0.14)
    ax.set_title("(b) Learning Rate Schedule (Cosine Decay)")
    ax.set_xlabel("Training Step")
    ax.set_ylabel(r"Learning Rate ($\times 10^{-4}$)")
    ax.set_ylim(bottom=0, top=max(lrs_scaled) * 1.15)
    ax.axvline(238, color="#64748B", linestyle=":", linewidth=1.2, label="End of Epoch 1")
    ax.legend(loc="upper right")

    # Panel 3: Gradient Norm
    ax = axes[2]
    ax.plot(
        train_steps,
        grad_norms,
        color="#7C3AED",
        linewidth=2.2,
        marker="o",
        markersize=4.5,
        label="Gradient L2 Norm",
    )
    ax.fill_between(train_steps, 0, grad_norms, color="#8B5CF6", alpha=0.12)
    ax.set_title("(c) Gradient Norm Stability")
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Gradient Norm")
    ax.set_ylim(bottom=0, top=max(grad_norms) * 1.15)
    ax.axvline(238, color="#64748B", linestyle=":", linewidth=1.2, label="End of Epoch 1")
    ax.legend(loc="upper right")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_grpo_curves(exp4_path: Path, exp5_path: Path, out_path: Path) -> None:
    exp4 = load_jsonl(exp4_path)
    exp5 = load_jsonl(exp5_path)

    s4 = [r["step"] for r in exp4]
    s5 = [r["step"] for r in exp5]

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.6), dpi=300)
    fig.suptitle(
        "Phase 4: Dual-GPU GRPO Training Dynamics — Exp 4 (Gen 1) vs. Exp 5 (Gen 2 Co-evolution)",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )

    # Panel (a): Hybrid Total Reward (raw + 7-step rolling average)
    ax = axes[0, 0]
    r4 = [r["mean_reward"] for r in exp4]
    r5 = [r["mean_reward"] for r in exp5]
    ax.plot(s4, r4, color="#2563EB", alpha=0.22, linewidth=1.1)
    ax.plot(
        s4,
        moving_average(r4, 7),
        color="#2563EB",
        linewidth=2.4,
        label=f"Exp 4 Gen 1 (MA-7, mean={np.mean(r4):.3f})",
    )
    ax.plot(s5, r5, color="#EA580C", alpha=0.22, linewidth=1.1)
    ax.plot(
        s5,
        moving_average(r5, 7),
        color="#EA580C",
        linewidth=2.4,
        label=f"Exp 5 Gen 2 (MA-7, mean={np.mean(r5):.3f})",
    )
    ax.axhline(0.0, color="#94A3B8", linestyle=":", linewidth=1.1)
    ax.set_title("(a) Hybrid Total Reward (Raw + 7-Step Moving Avg)")
    ax.set_xlabel("GRPO Step")
    ax.set_ylabel("Mean Hybrid Reward")
    ax.legend(loc="lower right")

    # Panel (b): EV Reward vs PRM Reward Decomposition (MA-7)
    ax = axes[0, 1]
    ev4 = moving_average([r["mean_ev_reward"] for r in exp4], 7)
    prm4 = moving_average([r["mean_prm_reward"] for r in exp4], 7)
    ev5 = moving_average([r["mean_ev_reward"] for r in exp5], 7)
    prm5 = moving_average([r["mean_prm_reward"] for r in exp5], 7)

    ax.plot(s4, prm4, color="#2563EB", linewidth=2.2, linestyle="-", label="Exp 4 — PRM Reward (DeBERTa v1)")
    ax.plot(s4, ev4, color="#2563EB", linewidth=2.0, linestyle="--", label="Exp 4 — EV Reward (MC)")
    ax.plot(s5, prm5, color="#EA580C", linewidth=2.2, linestyle="-", label="Exp 5 — PRM Reward (DeBERTa v2)")
    ax.plot(s5, ev5, color="#EA580C", linewidth=2.0, linestyle="--", label="Exp 5 — EV Reward (MC)")
    ax.axhline(0.0, color="#94A3B8", linestyle=":", linewidth=1.1)
    ax.set_title("(b) Reward Decomposition: PRM vs. EV (7-Step MA)")
    ax.set_xlabel("GRPO Step")
    ax.set_ylabel("Component Reward")
    ax.legend(loc="best", fontsize=8.8)

    # Panel (c): KL Divergence & Policy Loss
    ax = axes[1, 0]
    kl4 = [r["mean_kl"] for r in exp4]
    kl5 = [r["mean_kl"] for r in exp5]
    loss4 = [r["loss"] for r in exp4]
    loss5 = [r["loss"] for r in exp5]

    l1 = ax.plot(s4, kl4, color="#0284C7", linewidth=2.1, label="Exp 4 — KL Divergence")
    l2 = ax.plot(s5, kl5, color="#DC2626", linewidth=2.1, label="Exp 5 — KL Divergence")
    ax.set_xlabel("GRPO Step")
    ax.set_ylabel("Mean KL Divergence vs. Ref", color="#0F172A")
    ax.set_title("(c) KL Divergence & GRPO Surrogate Loss")

    ax2 = ax.twinx()
    ax2.grid(False)
    l3 = ax2.plot(
        s4,
        moving_average(loss4, 5),
        color="#0284C7",
        linestyle=":",
        linewidth=1.8,
        label="Exp 4 — Loss (MA-5)",
    )
    l4 = ax2.plot(
        s5,
        moving_average(loss5, 5),
        color="#DC2626",
        linestyle=":",
        linewidth=1.8,
        label="Exp 5 — Loss (MA-5)",
    )
    ax2.set_ylabel("GRPO Loss", color="#475569")
    lines = l1 + l2 + l3 + l4
    ax.legend(lines, [ln.get_label() for ln in lines], loc="upper right", fontsize=8.6)

    # Panel (d): EV-PRM Correlation & False Positive Rate (Reward Hacking Indicator)
    ax = axes[1, 1]
    corr4 = [r["corr_ev_prm"] for r in exp4]
    corr5 = [r["corr_ev_prm"] for r in exp5]
    fp4 = [r["false_positive_rate"] * 100.0 for r in exp4]
    fp5 = [r["false_positive_rate"] * 100.0 for r in exp5]

    c1 = ax.plot(s4, corr4, color="#059669", linewidth=2.2, label="Exp 4 — EV–PRM Corr")
    c2 = ax.plot(s5, corr5, color="#7C3AED", linewidth=2.2, label="Exp 5 — EV–PRM Corr")
    ax.set_xlabel("GRPO Step")
    ax.set_ylabel("Pearson Correlation (EV vs. PRM)")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("(d) EV–PRM Alignment & Mined False Positive Rate")

    ax2 = ax.twinx()
    ax2.grid(False)
    f1 = ax2.plot(s4, fp4, color="#059669", linestyle="--", linewidth=1.7, alpha=0.85, label="Exp 4 — FP Rate (%)")
    f2 = ax2.plot(s5, fp5, color="#7C3AED", linestyle="--", linewidth=1.7, alpha=0.85, label="Exp 5 — FP Rate (%)")
    ax2.set_ylabel("False Positive Rate (%)")
    ax2.set_ylim(0.0, 30.0)
    lines = c1 + c2 + f1 + f2
    ax.legend(lines, [ln.get_label() for ln in lines], loc="upper right", fontsize=8.6)

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_accuracy_and_bb100(reports_root: Path, out_path: Path) -> None:
    experiments = [
        ("exp0_baseline", "Exp 0\nBase"),
        ("exp1b_sft_fim", "Exp 1b\nSFT+FIM"),
        ("exp4_grpo_hybrid", "Exp 4\nGRPO Gen 1"),
        ("exp5_coevolution", "Exp 5\nCo-evol Gen 2"),
    ]

    loaded = []
    for folder, label in experiments:
        p = reports_root / folder / "summary.json"
        if p.exists():
            loaded.append((label, json.loads(p.read_text(encoding="utf-8"))))

    labels = [x[0] for x in loaded]
    x = np.arange(len(labels))

    step2 = [x[1]["overall"]["step2_hand_eval_acc"] * 100.0 for x in loaded]
    pot_odds = [x[1]["overall"]["pot_odds_accuracy"] * 100.0 for x in loaded]
    fmt = [x[1]["overall"]["format_validity_rate"] * 100.0 for x in loaded]
    cons = [x[1]["overall"]["logic_action_consistency"] * 100.0 for x in loaded]

    overall_bb = [x[1]["overall"]["bb_per_100"] for x in loaded]
    overall_ci = [x[1]["overall"]["bb_per_100_ci95"] for x in loaded]

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.4), dpi=300)
    fig.suptitle(
        "Pocket-R1 Progression Across Training Stages (2,000 Held-out Duplicate Deals)",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )

    # Panel (a): Reasoning & Format Accuracy
    ax = axes[0]
    w = 0.20
    b1 = ax.bar(x - 1.5 * w, step2, width=w, color="#2563EB", label="Step 2 Hand Eval Acc")
    b2 = ax.bar(x - 0.5 * w, pot_odds, width=w, color="#059669", label="Pot Odds Math Acc")
    b3 = ax.bar(x + 0.5 * w, fmt, width=w, color="#D97706", label="Format Validity")
    b4 = ax.bar(x + 1.5 * w, cons, width=w, color="#7C3AED", label="Logic–Action Consistency")

    for idx_b, bars in enumerate((b1, b2, b3, b4)):
        for bar in bars:
            h = bar.get_height()
            y_off = 1.4 if idx_b % 2 == 0 else 4.6
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + y_off,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.4,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Accuracy / Rate (%)")
    ax.set_title("(a) Chain-of-Thought Reasoning & Format Accuracy")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=8.8)

    # Panel (b): Overall BB/100 + Per-Opponent breakdown
    ax = axes[1]
    opponents = ["calling_station", "nit", "maniac", "tag"]
    opp_colors = {
        "calling_station": "#0EA5E9",
        "nit": "#10B981",
        "maniac": "#F59E0B",
        "tag": "#EF4444",
    }
    w_opp = 0.16
    offsets = [-1.5 * w_opp, -0.5 * w_opp, 0.5 * w_opp, 1.5 * w_opp]
    for opp, off in zip(opponents, offsets):
        vals = [d[1]["per_opponent"][opp]["bb_per_100"] for d in loaded]
        ax.bar(x + off, vals, width=w_opp, color=opp_colors[opp], alpha=0.82, label=f"vs {opp}")

    # Overlay overall BB/100 with 95% CI error bars
    ax.errorbar(
        x,
        overall_bb,
        yerr=overall_ci,
        fmt="D-",
        color="#0F172A",
        linewidth=2.0,
        markersize=6.5,
        capsize=5,
        label="Overall BB/100 (±95% CI)",
        zorder=10,
    )
    ax.axhline(0.0, color="#334155", linewidth=1.1, linestyle="-")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Win Rate (BB / 100 hands)")
    ax.set_title("(b) Per-Opponent & Overall Win Rate (BB/100)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=8.5)

    fig.tight_layout(rect=[0, 0.06, 1, 0.98])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot SFT, GRPO, and benchmark charts.")
    parser.add_argument("--reports-root", type=Path, default=Path("reports"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports/figures"))
    args = parser.parse_args()

    plot_sft_curves(
        args.reports_root / "exp1b_sft_fim" / "trainer_state.json",
        args.out_dir / "sft_training_curves.png",
    )
    plot_grpo_curves(
        args.reports_root / "exp4_grpo_hybrid" / "grpo_metrics.jsonl",
        args.reports_root / "exp5_coevolution" / "grpo_metrics.jsonl",
        args.out_dir / "grpo_reward_curves.png",
    )
    plot_accuracy_and_bb100(
        args.reports_root,
        args.out_dir / "accuracy_and_benchmark_progression.png",
    )
    print(f"Generated 3 charts in {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
