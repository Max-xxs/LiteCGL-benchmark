import gc
import json
from collections import OrderedDict
from math import ceil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import yaml
from matplotlib.colors import LinearSegmentedColormap

from data import GraphDataset, TaskLoader
from main import EXP_SETTINGS
from models import CosineBaseline, LiteExpertCL, RegularizedBaseline, StandardBaseline, TEENBaseline
from utils.common import seed_everything

REPO_ROOT = Path(__file__).resolve().parent


def compute_metrics(acc_matrix):
    if not acc_matrix or not acc_matrix[-1]:
        return 0.0, 0.0
    avg_acc = np.mean(acc_matrix[-1]) * 100
    avg_fgt = 0.0
    num_tasks = len(acc_matrix)
    if num_tasks > 1:
        forgetting = [acc_matrix[t][t] - acc_matrix[-1][t] for t in range(num_tasks - 1)]
        avg_fgt = np.mean(forgetting) * 100
    return float(avg_acc), float(avg_fgt)


def load_config(config_path, dataset, use_amp):
    config_file = Path(config_path)
    if not config_file.is_absolute():
        config_file = REPO_ROOT / config_file
    with open(config_file, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)["default"]

    exp_settings = EXP_SETTINGS[dataset]
    config["class_splits"] = exp_settings["class_splits"]
    config["split_S"] = exp_settings.get("split_S", config.get("split_S", 5))
    config["split_t"] = exp_settings.get("split_t", config.get("split_t", 3))
    config["split_v"] = exp_settings.get("split_v", config.get("split_v", 1))
    config["use_amp"] = use_amp
    return config


def build_task_loader(dataset, graph_dataset, config):
    return TaskLoader(
        batch_size=config.get("batch_size", 256),
        graph_dataset=graph_dataset,
        class_splits=config["class_splits"],
        split_S=config["split_S"],
        split_t=config["split_t"],
        split_v=config["split_v"],
    )


def get_num_sessions(dataset):
    return len(EXP_SETTINGS[dataset]["class_splits"])


def cold_green_cmap():
    return LinearSegmentedColormap.from_list(
        "cold_green",
        ["#1b2a6b", "#1f78b4", "#4dbbd5", "#31a354"],
    )


def _ensure_output_dir(output_prefix):
    output_path = Path(output_prefix)
    if output_path.parent != Path("."):
        output_path.parent.mkdir(parents=True, exist_ok=True)
    return str(output_path)


def plot_heatmaps(results_dict, dataset, ntrials, output_prefix):
    num_models = len(results_dict)
    cols = min(3, num_models)
    rows = (num_models + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4.8, rows * 4.8))
    axes = axes.flatten() if num_models > 1 else [axes]
    cmap = cold_green_cmap()
    cmap.set_bad(color="white")

    for idx, (name, res) in enumerate(results_dict.items()):
        matrices = [trial_data["acc_matrix"] for trial_data in res["trials"]]
        n_sessions = len(matrices[0])

        mean_matrix = []
        for i in range(n_sessions):
            row_len = len(matrices[0][i])
            mean_row = [np.mean([m[i][j] for m in matrices]) for j in range(row_len)]
            mean_matrix.append(mean_row)

        mat_np = np.full((n_sessions, n_sessions), np.nan)
        for i in range(n_sessions):
            for j in range(len(mean_matrix[i])):
                mat_np[i, j] = mean_matrix[i][j] * 100

        ax = axes[idx]
        sns.heatmap(
            mat_np,
            annot=False,
            cmap=cmap,
            vmin=0,
            vmax=100,
            ax=ax,
            cbar=True,
            linewidths=0.5,
            linecolor="black",
        )

        for _, spine in ax.spines.items():
            spine.set_visible(True)
            spine.set_color("black")
            spine.set_linewidth(1)

        ax.set_title(name, fontweight="bold")
        ax.set_xlabel("Tasks")
        ax.set_ylabel("Tasks")
        ax.set_xticks(np.arange(n_sessions) + 0.5)
        ax.set_xticklabels(np.arange(n_sessions))
        ax.set_yticks(np.arange(n_sessions) + 0.5)
        ax.set_yticklabels(np.arange(n_sessions))

    for idx in range(num_models, len(axes)):
        fig.delaxes(axes[idx])

    plt.tight_layout()
    plt.savefig(f"{output_prefix}_heatmaps_{dataset}_avg{ntrials}.png", dpi=300)
    plt.close()


def plot_learning_dynamics(results_dict, dataset, ntrials, output_prefix, highlight_name=None):
    plt.figure(figsize=(10, 6))
    markers = ["o", "s", "^", "v", "D", "p", "*", "X", "h", ">"]
    colors = ["#1f77b4", "#2ca02c", "#17becf", "#d62728", "#9467bd", "#8c564b", "#7f7f7f", "#bcbd22", "#e377c2", "#ff7f0e"]

    max_len = 0
    for idx, (name, res) in enumerate(results_dict.items()):
        all_histories = []
        for trial_data in res["trials"]:
            avg_acc_history = [np.mean(row) * 100 for row in trial_data["acc_matrix"]]
            all_histories.append(avg_acc_history)
        mean_history = np.mean(all_histories, axis=0)
        max_len = max(max_len, len(mean_history))
        tasks = np.arange(1, len(mean_history) + 1)

        is_highlight = highlight_name is not None and name == highlight_name
        linewidth = 3.0 if is_highlight else 1.8
        linestyle = "-" if is_highlight or "JOINT" in name else "--"

        plt.plot(
            tasks,
            mean_history,
            marker=markers[idx % len(markers)],
            color=colors[idx % len(colors)],
            label=name,
            linewidth=linewidth,
            linestyle=linestyle,
            markersize=7,
        )

    plt.xlabel("Tasks Learned", fontsize=12)
    plt.ylabel("Average Accuracy (%)", fontsize=12)
    plt.title(f"Learning Dynamics on {dataset} (Avg over {ntrials} trials)", fontsize=14)
    plt.ylim(0, 100)
    plt.xticks(np.arange(1, max_len + 1))
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=10)
    plt.tight_layout()
    plt.savefig(f"{output_prefix}_learning_dynamics_{dataset}_avg{ntrials}.png", dpi=300)
    plt.close()


def plot_joint_acc_dynamics(results_dict, dataset, ntrials, output_prefix, highlight_name=None):
    plt.figure(figsize=(10, 6))
    markers = ["o", "s", "^", "v", "D", "p", "*", "X", "h", ">"]
    colors = ["#1f77b4", "#2ca02c", "#17becf", "#d62728", "#9467bd", "#8c564b", "#7f7f7f", "#bcbd22", "#e377c2", "#ff7f0e"]

    max_len = 0
    for idx, (name, res) in enumerate(results_dict.items()):
        all_joint_histories = [
            [joint * 100 for joint in trial_data["joint_acc"]]
            for trial_data in res["trials"]
        ]
        mean_history = np.mean(all_joint_histories, axis=0)
        max_len = max(max_len, len(mean_history))
        tasks = np.arange(1, len(mean_history) + 1)

        is_highlight = highlight_name is not None and name == highlight_name
        linewidth = 3.0 if is_highlight else 1.8
        linestyle = "-" if is_highlight or "JOINT" in name else "--"

        plt.plot(
            tasks,
            mean_history,
            marker=markers[idx % len(markers)],
            color=colors[idx % len(colors)],
            label=name,
            linewidth=linewidth,
            linestyle=linestyle,
            markersize=7,
        )

    plt.xlabel("Tasks Learned", fontsize=12)
    plt.ylabel("Joint Accuracy (%)", fontsize=12)
    plt.title(f"Joint Accuracy Dynamics on {dataset} (Avg over {ntrials} trials)", fontsize=14)
    plt.ylim(0, 100)
    plt.xticks(np.arange(1, max_len + 1))
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=10)
    plt.tight_layout()
    plt.savefig(f"{output_prefix}_joint_acc_dynamics_{dataset}_avg{ntrials}.png", dpi=300)
    plt.close()


def print_and_save_summary_table(results_dict, dataset, ntrials, output_prefix):
    lines = []
    lines.append(f"\n{'=' * 118}")
    lines.append(f" Final Results across {ntrials} trials on {dataset}")
    lines.append(f"{'=' * 118}")
    lines.append(
        f"{'Model':<24} | {'AA (%)':<16} | {'AF (%)':<16} | {'Avg Joint Acc (%)':<20} | {'Final Joint Acc (%)':<22}"
    )
    lines.append(f"{'-' * 118}")

    for name, res in results_dict.items():
        aas = [trial["AA"] for trial in res["trials"]]
        afs = [trial["AF"] for trial in res["trials"]]
        avg_joints = [np.mean(trial["joint_acc"]) * 100 for trial in res["trials"]]
        joints = [trial["joint_acc"][-1] * 100 for trial in res["trials"]]

        aa_str = f"{np.mean(aas):.2f} ± {np.std(aas):.2f}"
        af_str = f"{np.mean(afs):.2f} ± {np.std(afs):.2f}"
        avg_joint_str = f"{np.mean(avg_joints):.2f} ± {np.std(avg_joints):.2f}"
        joint_str = f"{np.mean(joints):.2f} ± {np.std(joints):.2f}"
        lines.append(
            f"{name:<24} | {aa_str:<16} | {af_str:<16} | {avg_joint_str:<20} | {joint_str:<22}"
        )

    lines.append(f"{'=' * 118}\n")
    table_str = "\n".join(lines)
    print(table_str)
    with open(f"{output_prefix}_summary_table_{dataset}.txt", "w", encoding="utf-8") as f:
        f.write(table_str)


def finalize_results(results_dict, dataset, ntrials, output_prefix, highlight_name=None):
    output_prefix = _ensure_output_dir(output_prefix)
    with open(f"{output_prefix}_all_results_{dataset}.json", "w", encoding="utf-8") as f:
        json.dump(results_dict, f, indent=4)

    print("\nGenerating final summary and visualizations...")
    print_and_save_summary_table(results_dict, dataset, ntrials, output_prefix)
    plot_heatmaps(results_dict, dataset, ntrials, output_prefix)
    plot_learning_dynamics(results_dict, dataset, ntrials, output_prefix, highlight_name=highlight_name)
    plot_joint_acc_dynamics(results_dict, dataset, ntrials, output_prefix, highlight_name=highlight_name)
    print("Done! Visualizations, summary table, and JSON have been saved.")


def comparison_model_builders(dataset):
    num_sessions = get_num_sessions(dataset)
    return OrderedDict(
        [
            ("BARE", lambda tl, cfg, dev: StandardBaseline(tl, cfg, dev, mode="bare")),
            ("EWC", lambda tl, cfg, dev: RegularizedBaseline(tl, cfg, dev, mode="ewc")),
            ("MAS", lambda tl, cfg, dev: RegularizedBaseline(tl, cfg, dev, mode="mas")),
            ("LWF", lambda tl, cfg, dev: RegularizedBaseline(tl, cfg, dev, mode="lwf")),
            ("COSINE", lambda tl, cfg, dev: CosineBaseline(tl, cfg, dev)),
            ("TWP", lambda tl, cfg, dev: RegularizedBaseline(tl, cfg, dev, mode="twp")),
            ("TEEN", lambda tl, cfg, dev: TEENBaseline(tl, cfg, dev)),
            (
                "LiteExpertCL",
                lambda tl, cfg, dev: LiteExpertCL(
                    tl,
                    {**cfg, "max_experts": num_sessions},
                    dev,
                ),
            ),
            ("JOINT", lambda tl, cfg, dev: StandardBaseline(tl, cfg, dev, mode="joint")),
        ]
    )


def lite_capacity_builders(dataset):
    num_sessions = get_num_sessions(dataset)
    capacities = list(range(ceil(num_sessions / 2), num_sessions + 1))
    return OrderedDict(
        [
            (
                f"LiteExpertCL_{cap}exp",
                lambda tl, cfg, dev, cap=cap: LiteExpertCL(
                    tl,
                    {**cfg, "max_experts": cap},
                    dev,
                ),
            )
            for cap in capacities
        ]
    )


def run_experiment_suite(
    dataset,
    gpu,
    base_seed,
    use_amp,
    svd_dim,
    ntrials,
    model_builders,
    output_prefix,
    highlight_name=None,
    data_path=None,
):
    device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")
    data_root = REPO_ROOT / "data_files" if data_path is None else Path(data_path).expanduser()
    print(f"Loading dataset {dataset} (svd_dim={svd_dim})...")
    graph_dataset = GraphDataset(dataset, str(data_root), svd_dim=svd_dim)

    results_dict = {name: {"trials": []} for name in model_builders.keys()}

    for trial in range(ntrials):
        seed = base_seed + trial
        print(f"\n{'#' * 72}")
        print(f" Starting Trial {trial + 1}/{ntrials} (Seed: {seed})")
        print(f"{'#' * 72}")

        for model_name, builder in model_builders.items():
            print(f"\n>> Training {model_name} (Trial {trial + 1})")
            seed_everything(seed)

            config_path = "./configs/config_lite.yaml" if "LiteExpertCL" in model_name else "./configs/config.yaml"
            config = load_config(config_path, dataset, use_amp)

            task_loader = build_task_loader(dataset, graph_dataset, config)
            model = builder(task_loader, config, device)

            out = model.fit(trial=trial)
            AA, AF = compute_metrics(out["acc_matrix"])

            trial_res = {
                "trial": int(trial),
                "seed": int(seed),
                "acc_matrix": out["acc_matrix"],
                "joint_acc": out["joint_acc"],
                "AA": float(AA),
                "AF": float(AF),
                "AvgJointAcc": float(np.mean(out["joint_acc"]) * 100),
                "FinalJointAcc": float(out["joint_acc"][-1] * 100) if out["joint_acc"] else 0.0,
            }
            results_dict[model_name]["trials"].append(trial_res)
            print(f"[Trial {trial + 1} - {model_name}] AA: {AA:.2f}%, AF: {AF:.2f}%")

            del model
            del task_loader
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()

    finalize_results(
        results_dict,
        dataset,
        ntrials,
        output_prefix=output_prefix,
        highlight_name=highlight_name,
    )
    return results_dict
