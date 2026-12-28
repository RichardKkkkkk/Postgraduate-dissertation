"""Index experiment artifacts without importing PyTorch or opening weights."""

import csv
import json
from collections import defaultdict
from pathlib import Path, PureWindowsPath

from result_paths import build_run_artifact_paths

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
WEIGHTS = ROOT / "checkpoints"
OUTPUT = RESULTS / "reports" / "inventory"
FILES = {
    "summary": "_summary.json",
    "config": "_config.json",
    "metrics": "_metrics.csv",
    "checkpoint": "_best.pt",
}


def discover():
    # Scan both sides: a failed run may never have produced a summary.
    keys = set()
    for kind, suffix in FILES.items():
        weights = kind == "checkpoint"
        root = WEIGHTS if weights else RESULTS
        pattern = "*/*/*" if weights else "*/metrics/*/*"
        for path in root.glob(pattern + suffix):
            experiment = path.relative_to(root).parts[0]
            keys.add((experiment, path.parent.name, path.name.removesuffix(suffix)))
    return sorted(keys)


def read_run(experiment, model, run):
    paths = build_run_artifact_paths(RESULTS, WEIGHTS, model, run, experiment)
    files = {kind: paths[f"{kind}_path"] for kind in FILES}
    missing = [k for k, p in files.items() if not p.is_file() or not p.stat().st_size]
    issues = [f"missing/empty {k}" for k in missing]
    info = {}
    for kind in ("summary", "config"):
        if kind in missing:
            continue
        try:
            data = json.loads(files[kind].read_text(encoding="utf-8"))
            required = ("config", "selected_model") if kind == "summary" else ("training", "dataset", "outputs")
            if not isinstance(data, dict) or not all(isinstance(data.get(k), dict) for k in required):
                raise ValueError
            info[kind] = data
        except (OSError, ValueError):
            issues.append(f"invalid {kind}")

    summary = info.get("summary", {})
    settings = summary.get("config") or {}
    selected = summary.get("selected_model") or {}
    config = info.get("config", {})
    training = config.get("training") or {}
    if summary and (settings.get("model") != model or settings.get("run_name") != run
                    or selected.get("model_name") != model
                    or PureWindowsPath(str(selected.get("checkpoint_path", ""))).name != files["checkpoint"].name):
        issues.append("summary identity")
    if config and summary and (
        config.get("dataset", {}).get("name") != settings.get("dataset")
        or config.get("outputs", {}).get("run_name") != run
        or any(training.get(key) != settings.get(key) for key in ("seed", "lr", "split_seed"))
    ):
        issues.append("config mismatch")

    return dict(
        experiment=experiment, model=model, run=run,
        dataset=settings.get("dataset"), seed=settings.get("seed"),
        split_seed=settings.get("split_seed"), train_subset=settings.get("train_subset"),
        lr=settings.get("lr"), protocol=summary.get("test_evaluation_protocol", "unrecorded"),
        selected_epoch=selected.get("epoch"), test_acc=selected.get("test_acc"),
        test_loss=selected.get("test_loss"), issues="; ".join(issues),
        **{k: p.relative_to(ROOT).as_posix() if k not in missing else "" for k, p in files.items()},
    )


def overview(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["experiment"]].append(row)
    yield "# 本机实验索引"
    yield ""
    yield "由 `python index_experiments.py` 生成。点击实验名查看结果，点击权重数查看 checkpoint。"
    yield "在 [runs.csv](runs.csv) 按 experiment / model / seed 筛选；文件路径相对于仓库根目录。"
    yield "这里只检查文件配对和基本身份字段，不验证权重内容、计划完成度或统计可比性。"
    yield ""
    yield "| 实验 | 模型数¹ | 摘要 | 权重 | 学习率 | 文件异常 |"
    yield "|---|---:|---:|---:|---|---:|"
    for name, items in groups.items():
        models = {x["model"] for x in items if x["summary"]}
        summaries = sum(bool(x["summary"]) for x in items)
        count = sum(bool(x["checkpoint"]) for x in items)
        rate = ", ".join(sorted({str(x["lr"]) for x in items if x["lr"] is not None}))
        issues = sum(bool(x["issues"]) for x in items)
        yield (f"| [{name}](<../../{name}/>) | {len(models)} | {summaries} | "
               f"[{count}](<../../../checkpoints/{name}/>) | {rate} | {issues} |")
    yield ""
    yield "¹ 按有摘要的模型名统计。旧协议、smoke、diagnostic 也会列出，不代表可以合并统计。"
    yield ""
    yield "## 待核对"
    yield ""
    for row in rows:
        if row["issues"]:
            yield f"- `{row['experiment']} / {row['run']}`: {row['issues']}"


def main():
    rows = [read_run(*key) for key in discover()]
    if not rows:
        raise SystemExit("No experiment files found; existing index left untouched.")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "runs.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (OUTPUT / "README.md").write_text("\n".join(overview(rows)) + "\n", encoding="utf-8")
    print(f"{len(rows)} runs, {sum(bool(r['issues']) for r in rows)} to check: {OUTPUT}")


if __name__ == "__main__":
    main()
