"""
LiteExpertCL capacity sweep runner for the current CommunityExpertCL protocol.

This script keeps the existing data processing and task construction unchanged.
It evaluates LiteExpertCL with `max_experts` ranging from
`ceil(num_sessions / 2)` to `num_sessions` on the same dataset.
"""

import argparse
import warnings
from pathlib import Path

SCRIPT_ROOT = Path(__file__).resolve().parent

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run a LiteExpertCL max_experts sweep under the current protocol."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="coauthor-cs",
        help="Dataset name, e.g. cora, citeseer, coauthor-cs, amazon-computers.",
    )
    parser.add_argument("--gpu", type=int, default=0, help="GPU ID.")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed.")
    parser.add_argument(
        "--amp",
        action="store_true",
        help="Enable mixed precision training when supported.",
    )
    parser.add_argument(
        "--svd_dim",
        type=int,
        default=0,
        help="Truncated SVD target dimension (0 disables SVD).",
    )
    parser.add_argument(
        "--ntrials",
        type=int,
        default=5,
        help="Number of trials to run.",
    )
    parser.add_argument(
        "--data_path",
        type=str,
        default=str(SCRIPT_ROOT / "data_files"),
        help="Dataset cache directory.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(SCRIPT_ROOT),
        help="Directory used to save JSON, figures, and summary tables.",
    )
    parser.add_argument(
        "--output_prefix",
        type=str,
        default="lite_capacity",
        help="Filename prefix for saved artifacts.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    from experiment_utils import (
        get_num_sessions,
        lite_capacity_builders,
        run_experiment_suite,
    )

    output_prefix = str(Path(args.output_dir).expanduser() / args.output_prefix)
    num_sessions = get_num_sessions(args.dataset)
    highlight_name = f"LiteExpertCL_{num_sessions}exp"

    run_experiment_suite(
        dataset=args.dataset,
        gpu=args.gpu,
        base_seed=args.seed,
        use_amp=args.amp,
        svd_dim=args.svd_dim,
        ntrials=args.ntrials,
        model_builders=lite_capacity_builders(args.dataset),
        output_prefix=output_prefix,
        highlight_name=highlight_name,
        data_path=args.data_path,
    )


if __name__ == "__main__":
    main()
