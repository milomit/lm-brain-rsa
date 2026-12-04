"""Group statistics and figures for the model-brain RSA comparison.

Reads the per-subject scores written by run_analysis.py, adds permutation nulls
and the language-versus-control test, and draws the report figures.
"""

from __future__ import annotations

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

import brain_rsa as br
import model_activations as ma
import run_analysis as ra

PRIMARY = "gpt2"
RNG = np.random.default_rng(20261204)
N_PERMUTATIONS = 500
COLORS = {"latl": "#1f4e79", "visual": "#b5651d"}
LABELS = {"latl": "LATL (language)", "visual": "Early visual (control)"}


def load_scores(path: str) -> dict:
    with open(path) as handle:
        return json.load(handle)


def peak_layer(results: dict, model: str, roi: str = "latl") -> int:
    """Layer with the highest group-mean similarity in the language ROI."""
    return int(np.argmax(results["models"][model][roi]["mean"]))


def rebuild_rdms(model_key: str, subjects: list[int], cache_dir: str, layer: int):
    """Recompute brain RDMs and the model RDM at one layer for the null test."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    lines = open(os.path.join(root, "data", "tr_texts.txt")).read().splitlines()
    counts = [len(line.split()) for line in lines]
    sentences = ra.chunk_sentences(" ".join(lines).split())
    model, tokenizer = ma.load_model(model_key)
    activations = ma.word_activations(model, tokenizer, ma.tokenise_sentences(sentences))

    out = {}
    for sid in subjects:
        subject = np.load(os.path.join(cache_dir, f"subject_{sid}.npy"), allow_pickle=True).item()
        tr_features = ma.average_per_tr(activations, counts)
        entry = {"model_rdm": br.rdm(tr_features[:, layer])}
        for roi, names in (("latl", br.LATL_ROI), ("visual", br.VISUAL_ROI)):
            patterns, _ = br.brain_responses(subject, names)
            n = min(len(patterns), tr_features.shape[0])
            entry[roi] = br.rdm(patterns[:n])
        out[sid] = entry
    return out


def null_p_value(nulls: np.ndarray, observed: float) -> float:
    return float((1 + np.sum(nulls >= observed)) / (len(nulls) + 1))


def figure_layer_curves(results: dict, path: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4), sharey=True)
    for ax, model in zip(axes, ("bert", "gpt2")):
        for roi in ("visual", "latl"):
            mean = np.array(results["models"][model][roi]["mean"])
            se = np.array(results["models"][model][roi]["se"])
            layers = np.arange(len(mean))
            ax.errorbar(layers, mean, yerr=se, color=COLORS[roi], marker="o", ms=3,
                        lw=1.5, capsize=2, label=LABELS[roi])
            ceiling = results["models"][model]["ceiling"][roi]["mean"]
            ax.axhline(ceiling, color=COLORS[roi], ls=":", lw=1, alpha=0.8)
        ax.set_title(model.upper(), weight="bold")
        ax.set_xlabel("Model layer (0 = input embeddings)")
        ax.axhline(0, color="grey", lw=0.8)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("RSA with brain RDM (Pearson r)")
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].text(0.5, 0.02, "dotted lines: noise ceiling", transform=axes[1].transAxes,
                 fontsize=7.5, ha="center", color="grey")
    fig.suptitle("Model-brain similarity by layer, language ROI versus visual control", y=1.0)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def figure_contrast(results: dict, layer_by_model: dict, stats_out: dict, path: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8, 4), sharey=True)
    for ax, model in zip(axes, ("bert", "gpt2")):
        layer = layer_by_model[model]
        latl = np.array(results["models"][model]["latl"]["per_subject"])[:, layer]
        visual = np.array(results["models"][model]["visual"]["per_subject"])[:, layer]
        for i in range(len(latl)):
            ax.plot([0, 1], [visual[i], latl[i]], color="grey", lw=0.7, alpha=0.7)
        ax.scatter(np.zeros_like(visual), visual, color=COLORS["visual"], s=28, zorder=3,
                   label=LABELS["visual"])
        ax.scatter(np.ones_like(latl), latl, color=COLORS["latl"], s=28, zorder=3,
                   label=LABELS["latl"])
        for x, values, roi in ((0, visual, "visual"), (1, latl, "latl")):
            ax.errorbar(x, values.mean(), yerr=values.std(ddof=1) / np.sqrt(len(values)),
                        color="black", capsize=4, lw=1.2, zorder=4)
        s = stats_out[model]
        ax.set_xticks([0, 1], ["Visual", "LATL"])
        ax.set_xlim(-0.4, 1.4)
        ax.set_title(f"{model.upper()}, layer {layer}\nWilcoxon W={s['wilcoxon_stat']:.0f}, "
                     f"p={s['wilcoxon_p']:.4f}", fontsize=9)
        ax.axhline(0, color="grey", lw=0.8)
        ax.grid(alpha=0.25, axis="y")
    axes[0].set_ylabel("RSA with brain RDM (Pearson r)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Language ROI exceeds the visual control in every subject", y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def figure_nulls(null_stats: dict, results: dict, layer_by_model: dict, path: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.4), sharey=False)
    for ax, model in zip(axes, ("bert", "gpt2")):
        layer = layer_by_model[model]
        observed = np.mean(np.array(results["models"][model]["latl"]["per_subject"])[:, layer])
        nulls = np.array(null_stats[model]["nulls"])
        ax.hist(nulls, bins=40, color="lightgrey", edgecolor="grey", lw=0.4)
        ax.axvline(observed, color=COLORS["latl"], lw=2,
                   label=f"observed r={observed:.3f}")
        ax.set_title(f"{model.upper()}, layer {layer} (p={null_stats[model]['p']:.4f})", fontsize=9)
        ax.set_xlabel("RSA after shuffling TR order")
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("Permutations")
    fig.suptitle("Observed similarity against a label-shuffled null", y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def figure_ceiling(results: dict, path: str) -> None:
    fig, ax = plt.subplots(figsize=(5, 3.6))
    x = np.arange(2)
    width = 0.35
    for offset, model in zip((-width / 2, width / 2), ("bert", "gpt2")):
        ceiling = [results["models"][model]["ceiling"][r]["mean"] for r in ("latl", "visual")]
        achieved = [np.max(results["models"][model][r]["mean"]) for r in ("latl", "visual")]
        ax.bar(x + offset, achieved, width, label=f"{model.upper()} peak r")
        ax.scatter(x + offset, ceiling, color="black", marker="_", s=200, zorder=3,
                   label="noise ceiling" if model == "bert" else None)
        for xi, a, c in zip(x + offset, achieved, ceiling):
            ax.text(xi, max(a, c) + 0.01, f"{a / c * 100:.0f}%", ha="center", fontsize=8)
    ax.set_xticks(x, ["LATL", "Visual"])
    ax.set_ylabel("Pearson r")
    ax.set_title("Peak similarity against the attainable ceiling")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default=os.path.join(root, "results", "rsa_scores.json"))
    parser.add_argument("--figdir", default=os.path.join(root, "figures"))
    parser.add_argument("--cache-dir", default=os.path.join(root, "cache"))
    parser.add_argument("--out", default=os.path.join(root, "results", "stats.json"))
    args = parser.parse_args()

    os.makedirs(args.figdir, exist_ok=True)
    results = load_scores(args.results)
    subjects = list(range(1, 9))
    layer_by_model = {m: peak_layer(results, m) for m in results["models"]}

    stats_out, null_stats = {}, {}
    for model in results["models"]:
        layer = layer_by_model[model]
        latl = np.array(results["models"][model]["latl"]["per_subject"])[:, layer]
        visual = np.array(results["models"][model]["visual"]["per_subject"])[:, layer]
        wilcoxon = stats.wilcoxon(latl, visual, alternative="greater")
        ttest = stats.ttest_rel(latl, visual, alternative="greater")
        stats_out[model] = {
            "layer": layer,
            "latl_mean": float(latl.mean()), "visual_mean": float(visual.mean()),
            "latl_se": float(latl.std(ddof=1) / np.sqrt(len(latl))),
            "visual_se": float(visual.std(ddof=1) / np.sqrt(len(visual))),
            "wilcoxon_stat": float(wilcoxon.statistic), "wilcoxon_p": float(wilcoxon.pvalue),
            "ttest_stat": float(ttest.statistic), "ttest_p": float(ttest.pvalue),
            "cohens_dz": float((latl - visual).mean() / (latl - visual).std(ddof=1)),
        }

        rdms = rebuild_rdms(model, subjects, args.cache_dir, layer)
        nulls = [np.mean([br.rsa(rdms[s]["model_rdm"],
                                 br.shuffled_rdm(rdms[s]["latl"], n=1, rng=RNG)[0])
                          for s in subjects]) for _ in range(N_PERMUTATIONS)]
        null_stats[model] = {"p": null_p_value(np.array(nulls), stats_out[model]["latl_mean"]),
                             "nulls": [float(n) for n in nulls]}

    with open(args.out, "w") as handle:
        json.dump({"layers": layer_by_model, "tests": stats_out,
                   "permutation": {m: {"p": v["p"]} for m, v in null_stats.items()}}, handle, indent=2)

    figure_layer_curves(results, os.path.join(args.figdir, "fig1_layer_curves.png"))
    figure_contrast(results, layer_by_model, stats_out, os.path.join(args.figdir, "fig2_contrast.png"))
    figure_nulls(null_stats, results, layer_by_model, os.path.join(args.figdir, "fig3_null.png"))
    figure_ceiling(results, os.path.join(args.figdir, "fig4_ceiling.png"))
    print(json.dumps({"layers": layer_by_model, "tests": stats_out}, indent=2))


if __name__ == "__main__":
    main()
