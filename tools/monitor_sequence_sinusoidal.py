"""Monitor the authorised fixed-PE sweep without modifying training or results."""

import argparse
import csv
import ctypes
from ctypes import wintypes
from datetime import datetime
import json
import math
from pathlib import Path
import statistics
import time


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "results/cifar10_sequence_sinusoidal_2models_5seeds_lr3e4"
REPORT = EXPERIMENT / "reports/monitor"
REFERENCE = ROOT / "results/cifar10_final_vit_models_5seeds/metrics/vit_row_sinusoidal/cifar10final_vit_row_sinusoidal_seed42_config.json"
STDOUT = ROOT / "results/logs/sequence_sinusoidal_20261005.stdout.log"
STDERR = ROOT / "results/logs/sequence_sinusoidal_20261005.stderr.log"
MODELS = ("vit_row_major_sinusoidal_1d", "vit_col_major_sinusoidal_1d")
SEEDS = tuple(range(42, 47))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save_status(value):
    REPORT.mkdir(parents=True, exist_ok=True)
    pending = REPORT / "status.pending.json"
    pending.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    pending.replace(REPORT / "status.json")


def scan():
    reference = read_json(REFERENCE)
    completed, issues = [], []
    for model in MODELS:
        order = "normal_row" if model == MODELS[0] else "normal_col"
        for seed in SEEDS:
            run = f"seq1d_{model}_seed{seed}"
            folder = EXPERIMENT / "metrics" / model
            config_path = folder / f"{run}_config.json"
            summary_path = folder / f"{run}_summary.json"
            if not summary_path.exists():
                continue
            try:
                config = read_json(config_path)
                summary = read_json(summary_path)
                selected = summary["selected_model"]
                problems = []
                expected_training = {**reference["training"], "seed": seed}
                for key, expected in expected_training.items():
                    if config["training"].get(key) != expected:
                        problems.append(f"training.{key}")
                for key, expected in reference["model"].items():
                    if config["model"].get(key) != expected:
                        problems.append(f"model.{key}")
                for key in ("name", "train_size", "val_size", "test_size", "image_size"):
                    if config["dataset"].get(key) != reference["dataset"].get(key):
                        problems.append(f"dataset.{key}")
                if config["model"].get("unfolding") != order:
                    problems.append("model.unfolding")
                expected_selected = dict(model_name=model, position_encoding="sinusoidal_1d",
                                         unfolding=order, position_assignment="sequence_slot")
                for key, expected in expected_selected.items():
                    if selected.get(key) != expected:
                        problems.append(f"selected_model.{key}")
                if summary.get("test_evaluation_protocol") != "selected_checkpoint_only":
                    problems.append("test_evaluation_protocol")
                if not (1 <= selected["epoch"] <= 100):
                    problems.append("selected epoch")
                checkpoint = ROOT / selected["checkpoint_path"]
                if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
                    problems.append("missing checkpoint")
                row = dict(model=model, seed=seed, selected_epoch=selected["epoch"],
                           source_summary=str(summary_path.relative_to(ROOT)))
                for metric in ("test_acc", "test_loss", "test_macro_f1"):
                    value = float(selected[metric])
                    if not math.isfinite(value) or value < 0:
                        problems.append(metric)
                    if metric != "test_loss" and value > 1:
                        problems.append(metric + " outside [0,1]")
                    row[metric] = value
                if problems:
                    issues.append(dict(run=run, problems=problems))
                else:
                    completed.append(row)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                issues.append(dict(run=run, problems=[str(exc)]))
    return completed, issues


def write_csv(name, rows):
    with (REPORT / name).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def interval(values):
    avg = statistics.mean(values)
    sd = statistics.stdev(values)
    half = 2.776 * sd / math.sqrt(len(values))
    return dict(n=len(values), mean=avg, sample_sd=sd, ci95_half_width=half,
                ci95_low=avg-half, ci95_high=avg+half)


def summarise(rows):
    write_csv("per_seed_selected_test.csv", rows)
    summaries, paired = [], []
    for metric in ("test_acc", "test_loss", "test_macro_f1"):
        scale = 100 if metric == "test_acc" else 1
        unit = "percentage_points" if metric == "test_acc" else "raw"
        for model in MODELS:
            values = [r[metric] * scale for r in rows if r["model"] == model]
            summaries.append(dict(model=model, metric=metric, unit=unit, **interval(values)))
        by_model = {m: {r["seed"]: r[metric] for r in rows if r["model"] == m} for m in MODELS}
        differences = [(by_model[MODELS[1]][s] - by_model[MODELS[0]][s]) * scale for s in SEEDS]
        paired.append(dict(contrast="column_minus_row", metric=metric, unit=unit,
                           **interval(differences)))
    write_csv("summary_95ci.csv", summaries)
    write_csv("paired_column_minus_row_95ci.csv", paired)
    return summaries, paired


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pid", type=int, required=True, help="Existing sweep PID to watch")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--interval", type=int, default=60)
    args = parser.parse_args()
    if args.interval < 1:
        parser.error("interval must be positive")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.OpenProcess(0x100000, False, args.pid)
    previous = None
    try:
        while True:
            rows, issues = scan()
            wait_result = kernel.WaitForSingleObject(handle, 0) if handle else None
            alive = wait_result == 258  # WAIT_TIMEOUT: original process has not exited.
            process_state = "running" if alive else ("exited" if wait_result == 0 else "unknown")
            stdout = STDOUT.read_text(encoding="utf-8", errors="replace") if STDOUT.exists() else ""
            stderr = STDERR.read_text(encoding="utf-8", errors="replace") if STDERR.exists() else ""
            fatal = any(marker in stderr for marker in ("Traceback (most recent call last)", "CUDA out of memory"))
            runs = [line for line in stdout.splitlines() if line.startswith("Run name:")]
            epochs = [line for line in stdout.splitlines() if line.startswith("Epoch ")]
            age = time.time()-STDOUT.stat().st_mtime if STDOUT.exists() else None
            state = "running"
            if issues or fatal:
                state = "needs_attention"
            elif len(rows) == 10:
                state = "complete"
            elif not alive:
                state = "needs_attention"
            elif age is not None and age > 900:
                state = "check_progress"  # Not proof of a hang; never kill/restart training.
            status = dict(updated_at=datetime.now().astimezone().isoformat(), state=state,
                          sweep_pid=args.pid, process_state=process_state,
                          completed_runs=len(rows), expected_runs=10,
                          current_run=runs[-1] if runs else None,
                          latest_epoch=epochs[-1] if epochs else None,
                          log_age_seconds=age, issues=issues, stderr_tail=stderr[-3000:],
                          reference_config=str(REFERENCE), completed=rows)
            if state == "complete":
                status["summary"], status["paired_effects"] = summarise(rows)
            save_status(status)
            message = f"{state}: {len(rows)}/10 | {status['current_run']} | {status['latest_epoch']}"
            if message != previous:
                print(datetime.now().isoformat(timespec="seconds"), message, flush=True)
                previous = message
            if args.once or state == "complete" or (not alive and state == "needs_attention"):
                return
            time.sleep(args.interval)
    finally:
        if handle:
            kernel.CloseHandle(handle)


if __name__ == "__main__":
    main()
