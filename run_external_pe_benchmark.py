"""Run the six-model external PE benchmark serially, without any login task."""

import argparse
import contextlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from datasets.external_pe_data import EXTERNAL_DATASETS, SPLIT_PROTOCOLS
from prepare_external_pe_data import EUROSAT, PCAM, prepare


MODELS = (
    "vit_row_major_sinusoidal_1d",
    "vit_col_major_sinusoidal_1d",
    "vit_learnable_position",
    "vit_multiplicative_sinusoidal_shifted",
    "vit_additive_sinusoidal_shifted",
    "vit_radial_sinusoidal",
)
SEEDS = (42, 43, 44, 45, 46)
OUTPUT = Path("results/reports/external_pe_20261125")


def experiment_name(dataset, smoke=False):
    suffix = "smoke" if smoke else "6models_5seeds_lr3e4"
    return f"{dataset}_external_pe_64px_{suffix}"


def run_prefix(dataset, smoke=False):
    return f"{dataset}ext{'smoke' if smoke else ''}"


def expected_summaries(dataset, smoke=False):
    directory = Path("results") / experiment_name(dataset, smoke) / "metrics"
    return [(model, seed, directory / model / f"{run_prefix(dataset, smoke)}_{model}_seed{seed}_summary.json")
            for seed in (SEEDS[:1] if smoke else SEEDS) for model in MODELS]


def audit_existing(dataset, smoke=False):
    fingerprints = set()
    count = 0
    for model, seed, path in expected_summaries(dataset, smoke):
        if not path.is_file():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        cfg = payload["config"]
        details = json.loads(path.with_name(path.name.replace("_summary", "_config")).read_text(encoding="utf-8"))
        data = details["dataset"]
        expected = {
            "model": model, "dataset": dataset, "seed": seed, "split_seed": 42,
            "epochs": 1 if smoke else 100, "batch_size": 128, "lr": .0003, "weight_decay": .05,
            "train_subset": 128 if smoke else None, "val_subset": 64 if smoke else None,
            "test_subset": 64 if smoke else None, "early_stopping_metric": "val_acc",
            "early_stopping_min_delta": .001, "early_stopping_patience": 10,
            "lr_plateau_patience": 5, "lr_plateau_factor": .5, "lr_plateau_min_lr": 1e-6,
            "embedding_dropout": 0.0, "attention_dropout": 0.0,
            "projection_dropout": 0.0, "mlp_dropout": 0.0, "num_workers": 2, "val_ratio": .1,
        }
        mismatched = [key for key, value in expected.items() if cfg[key] != value]
        if mismatched or payload["test_evaluation_protocol"] != "selected_checkpoint_only":
            raise ValueError(f"Unexpected protocol in {path}: {mismatched}")
        if (details["model"]["img_size"], details["model"]["patch_size"]) != (64, 8):
            raise ValueError(f"Unexpected image/patch size in {path}")
        sizes = (128, 64, 64) if smoke else EXTERNAL_DATASETS[dataset][2]
        if tuple(data[f"{part}_size"] for part in ("train", "val", "test")) != sizes:
            raise ValueError(f"Unexpected split sizes in {path}")
        if (data["split_protocol"] != SPLIT_PROTOCOLS[dataset] or
                data["preprocessing"] != "rgb_bilinear_antialias_minus1_to_1_no_augmentation_v1"):
            raise ValueError(f"Unexpected split/preprocessing in {path}")
        fingerprints.add(data["split_fingerprint"])
        checkpoint = Path(payload["selected_model"]["checkpoint_path"])
        if not checkpoint.is_file() or not path.with_name(path.name.replace("_summary.json", "_metrics.csv")).is_file():
            raise FileNotFoundError(f"Selected checkpoint or metrics missing for {path}")
        count += 1
    if len(fingerprints) > 1:
        raise ValueError(f"Split fingerprints differ in {dataset}")
    return count


def build_command(dataset, smoke):
    return [
        sys.executable, "-u", "run_seed_sweep.py", "--models", *MODELS,
        "--dataset", dataset, "--seeds", *map(str, SEEDS[:1] if smoke else SEEDS),
        "--split-seed", "42", "--epochs", "1" if smoke else "100",
        "--image-size", "64", "--batch-size", "128", "--lr", "3e-4",
        "--weight-decay", "0.05", "--num-workers", "2", "--val-ratio", "0.1",
        "--early-stopping-metric", "val_acc", "--early-stopping-patience", "10",
        "--early-stopping-min-delta", "0.001", "--lr-plateau-patience", "5",
        "--lr-plateau-factor", "0.5", "--lr-plateau-min-lr", "1e-6",
        "--experiment-name", experiment_name(dataset, smoke), "--run-prefix", run_prefix(dataset, smoke),
        "--skip-existing", "--skip-reports",
        *(["--train-subset", "128", "--val-subset", "64", "--test-subset", "64"] if smoke else []),
    ]


def ready(dataset):
    root = Path("data")
    if dataset == "dtd":
        archive = root / "dtd-r1.0.1.tar.gz"
        return ((root / "dtd/dtd/labels/train1.txt").is_file() or
                (archive.is_file() and archive.stat().st_size >= 625_239_812))
    if dataset == "eurosat":
        return (root / "eurosat").is_dir() or any(
            (root / name).is_file() and (root / name).stat().st_size >= 94_000_000
            for name, _ in EUROSAT
        )
    directory = root / "pcam"
    return (all(any((directory / f"camelyonpatch_level_2_split_{part}{ext}").is_file()
                    for ext in (".h5", ".h5.gz")) for part in PCAM) or
            len(list((directory / "zenodo").glob("*.h5.gz"))) == len(PCAM))


def log(message):
    print(f"{datetime.now().astimezone().isoformat(timespec='seconds')} {message}", flush=True)


@contextlib.contextmanager
def exclusive_runner():
    """OS lock is released even if Python is interrupted; keep the lockfile."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":
        import msvcrt

        def lock(file):
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        def lock(file):
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with (OUTPUT / "runner.lock").open("a+b") as file:
        file.seek(0)
        lock(file)
        yield


def main():
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=tuple(EXTERNAL_DATASETS), default=list(EXTERNAL_DATASETS))
    parser.add_argument("--wait-hours", type=float, default=0, help="Maximum wait for unfinished downloads while no suite is ready.")
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    pending = list(dict.fromkeys(args.datasets))
    deadline = time.monotonic() + args.wait_hours * 3600
    with exclusive_runner():
        while pending:
            failures = []
            for dataset in pending.copy():
                if not ready(dataset):
                    continue
                try:
                    prepare(Path("data"), dataset)
                except ValueError as error:
                    failures.append(f"{dataset}: {error}")
                    continue
                for smoke in ((True,) if args.smoke_only else (True, False)):
                    count = audit_existing(dataset, smoke)
                    goal = len(expected_summaries(dataset, smoke))
                    log(f"{experiment_name(dataset, smoke)}: {count}/{goal}")
                    if count < goal:
                        subprocess.run(build_command(dataset, smoke), check=True)
                    if audit_existing(dataset, smoke) != goal:
                        raise ValueError(f"Incomplete outputs for {experiment_name(dataset, smoke)}")
                    log(f"{experiment_name(dataset, smoke)}: verified {goal}/{goal}")
                pending.remove(dataset)
                if not args.smoke_only:
                    complete = [name for name in EXTERNAL_DATASETS
                                if audit_existing(name) == len(expected_summaries(name))]
                    subprocess.run([sys.executable, "generate_external_pe_report.py", "--datasets", *complete], check=True)
            if pending:
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"Pending data: {', '.join(pending)}; {'; '.join(failures)}")
                log(f"Waiting for {', '.join(pending)}. {'; '.join(failures)}")
                time.sleep(60)
        log("External PE benchmark complete")


if __name__ == "__main__":
    main()
