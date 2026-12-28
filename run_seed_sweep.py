import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path, PureWindowsPath

from experiment_options import TRAIN_OPTIONS, add_training_options
from models.registry import DEFAULT_MODELS, EXPERIMENT_REGISTRY
from paper_plotting import get_model_label
from result_paths import build_run_artifact_paths, build_run_name


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run multiple seeds and generate one comparison report per seed."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=tuple(EXPERIMENT_REGISTRY.keys()),
        default=DEFAULT_MODELS,
        help="Models to run for each seed.",
    )
    parser.add_argument(
        "--all-models",
        action="store_true",
        help="Run every registered model. Overrides --models.",
    )
    parser.add_argument(
        "--exclude-models",
        nargs="+",
        choices=tuple(EXPERIMENT_REGISTRY.keys()),
        default=[],
        help="Models to remove from the selected sweep.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        required=True,
        help="Seeds to sweep, for example: --seeds 42 43 44",
    )
    add_training_options(parser, sweep=True)
    parser.add_argument(
        "--run-prefix",
        type=str,
        default=None,
        help="Optional prefix for run names. Example: june08 -> june08_vit_rope_seed42",
    )
    parser.add_argument(
        "--report-prefix",
        type=str,
        default="seed_compare",
        help="Prefix for per-seed report folders.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Reuse complete matching runs only. Conflicting or incomplete runs stop the sweep.",
    )
    parser.add_argument(
        "--skip-reports",
        action="store_true",
        help="Run training only and do not generate per-seed comparison reports.",
    )
    parser.add_argument(
        "--with-ppt",
        action="store_true",
        help="Also export PPT files for each seed report. Default is plots/CSV/overview only.",
    )
    return parser.parse_args()


def build_report_name(seed: int, report_prefix: str, run_prefix: str | None):
    if run_prefix:
        return f"{report_prefix}_{run_prefix}_seed{seed}"
    return f"{report_prefix}_seed{seed}"


def train_options(args, model_name, seed):
    defaults = EXPERIMENT_REGISTRY[model_name].defaults
    options = {key: getattr(args, key) for key in TRAIN_OPTIONS}
    for key in defaults:
        if options[key] is None:
            options[key] = defaults[key]
    return dict(
        options, model=model_name, seed=seed,
        experiment_name=args.experiment_name or args.dataset,
        run_name=build_run_name(model_name, seed, args.run_prefix),
    )


def can_reuse_run(args, model_name, seed):
    expected = train_options(args, model_name, seed)
    paths = build_run_artifact_paths(
        args.results_dir, args.checkpoint_dir, model_name,
        expected["run_name"], expected["experiment_name"],
    )
    artifacts = [paths[f"{key}_path"] for key in ("summary", "metrics", "config", "checkpoint")]
    if not any(path.exists() for path in artifacts):
        return False
    for path in artifacts:
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Incomplete run: missing or empty {path}. Use a new experiment name.")

    summary_path = paths["summary_path"]
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    saved = summary["config"]
    mismatch = [key for key, value in expected.items() if key not in saved or saved[key] != value]
    if summary.get("test_evaluation_protocol") != "selected_checkpoint_only":
        mismatch.append("test_evaluation_protocol")
    config = json.loads(paths["config_path"].read_text(encoding="utf-8"))
    if config["dataset"]["name"] != args.dataset:
        mismatch.append("config.dataset")
    if Path(saved["data_dir"]) != Path(args.data_dir):
        mismatch.append("data_dir")
    if config["outputs"]["run_name"] != expected["run_name"]:
        mismatch.append("config.run_name")
    for key, value in config["training"].items():
        if key in expected and expected[key] != value:
            mismatch.append(f"training.{key}")
    if mismatch:
        raise ValueError(f"Cannot reuse {summary_path}: conflicting fields {mismatch}")

    selected = summary["selected_model"]
    epoch = selected["epoch"]
    with paths["metrics_path"].open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not (
        selected["model_name"] == model_name
        and PureWindowsPath(selected["checkpoint_path"]).name == paths["checkpoint_path"].name
        and epoch == summary["early_stopping"]["best_epoch"]
        and 1 <= epoch <= len(rows) == summary["final_epoch"]["epoch"]
        and all(int(row["epoch"]) == i for i, row in enumerate(rows, 1))
        and math.isclose(float(rows[epoch - 1]["val_acc"]), selected["val_acc"], abs_tol=1e-6)
        and 0 <= selected["test_acc"] <= 1 and math.isfinite(selected["test_loss"])
    ):
        raise ValueError(f"Inconsistent selected checkpoint or history: {summary_path}")
    return True


def append_optional_arg(command: list[str], flag: str, value):
    if value is None:
        return
    command.extend([flag, str(value)])


def run_command(command: list[str]):
    print("")
    print("Running command:")
    print(" ".join(command))
    subprocess.run(command, check=True)


def build_train_command(args, model_name: str, seed: int):
    command = [sys.executable, "train_cifar10_experiment.py"]
    options = train_options(args, model_name, seed)
    options.update(data_dir=args.data_dir, results_dir=args.results_dir, checkpoint_dir=args.checkpoint_dir)
    for key, value in options.items():
        append_optional_arg(command, "--" + key.replace("_", "-"), value)
    return command


def build_report_command(args, seed: int, run_specs: list[tuple[str, str]]):
    command = [
        sys.executable,
        "generate_comparison_report.py",
        "--results-dir",
        str(args.results_dir),
        "--report-name",
        build_report_name(seed, args.report_prefix, args.run_prefix),
        "--title",
        f"Seed {seed} Model Comparison",
    ]
    append_optional_arg(command, "--experiment-name", args.experiment_name or args.dataset)
    if not args.with_ppt:
        command.append("--skip-ppt")
    for run_name, label in run_specs:
        command.extend(["--run", f"{run_name}={label}"])
    return command


def main():
    args = parse_args()
    model_names = list(EXPERIMENT_REGISTRY.keys()) if args.all_models else list(args.models)
    excluded_model_names = set(args.exclude_models)
    model_names = [model_name for model_name in model_names if model_name not in excluded_model_names]
    if not model_names:
        raise ValueError("No models selected. Check --models, --all-models, and --exclude-models.")

    if len(set(args.seeds)) != len(args.seeds) or len(set(model_names)) != len(model_names):
        raise ValueError("Duplicate seeds or models would overwrite a run")

    for seed in args.seeds:
        print("")
        print(f"===== Seed {seed} =====")
        run_specs = []
        for model_name in model_names:
            run_name = build_run_name(model_name, seed, args.run_prefix)
            run_specs.append((run_name, get_model_label(model_name)))

            if args.skip_existing and can_reuse_run(args, model_name, seed):
                print(f"Skipping existing run: {run_name}")
                continue

            train_command = build_train_command(args, model_name, seed)
            run_command(train_command)

        if args.skip_reports:
            continue

        report_command = build_report_command(args, seed, run_specs)
        run_command(report_command)


if __name__ == "__main__":
    main()
