from __future__ import annotations

import argparse
import csv
import json
import random
import re
import shutil
from pathlib import Path


SEED = 20260727
APP_ALLOCATION = {
    "Toutiao": 8,
    "Weibo": 7,
    "Douyin": 7,
    "Taobao": 7,
    "Ctrip": 7,
    "Xiaohongshu": 7,
    "Bilibili": 7,
}
SOURCE_DIRS = {
    "Toutiao": [
        "auto_explore/results/ablation/20260510_235147_今日头条/E0_full/run_001/data/paths",
    ],
    "Weibo": [
        "auto_explore/results/ablation/20260509_020936_微博/E0_full/run_001/data/paths",
    ],
    "Douyin": [
        "auto_explore/results/single/20260530_234440_抖音/paths",
    ],
    "Taobao": [
        "auto_explore/results/ablation/20260429_001630_淘宝/E0_full/run_001/data/paths",
    ],
    "Ctrip": [
        "auto_explore/results/single/20260719_200914_xiecheng/paths",
    ],
    "Xiaohongshu": [
        "auto_explore/results/single/20260602_195603_小红书/paths",
    ],
    "Bilibili": [
        "auto_explore/results/single/20260601_161110_哔哩哔哩/paths",
        "auto_explore/results/single/20260602_162115_哔哩哔哩/paths",
    ],
}
NUMBERED_IMAGE = re.compile(r"^\d+\.jpg$")
CLICK_IMAGE = re.compile(r"^\d+_click_point\.jpg$")
METADATA_FILES = {"actions.json", "react.json", "trace_meta.json"}


def eligible_paths(repo: Path, relative_sources: list[str]) -> list[Path]:
    candidates: list[Path] = []
    for relative_source in relative_sources:
        source = repo / relative_source
        if not source.is_dir():
            raise FileNotFoundError(source)
        for path_dir in source.glob("path_*"):
            names = {file.name for file in path_dir.iterdir() if file.is_file()}
            image_count = sum(bool(NUMBERED_IMAGE.fullmatch(name)) for name in names)
            if {"actions.json", "react.json"} <= names and image_count >= 2:
                candidates.append(path_dir)
    return candidates


def copy_review_artifacts(source: Path, destination: Path) -> int:
    destination.mkdir(parents=True)
    copied = 0
    for file in source.iterdir():
        if not file.is_file():
            continue
        if file.name in METADATA_FILES or NUMBERED_IMAGE.fullmatch(file.name) or CLICK_IMAGE.fullmatch(file.name):
            shutil.copy2(file, destination / file.name)
            copied += 1
    return copied


def load_run_settings(source: Path) -> tuple[int, int]:
    metrics_path = next(
        (candidate / "metrics.json" for candidate in [source, *source.parents] if (candidate / "metrics.json").exists()),
        None,
    )
    if metrics_path is None:
        raise FileNotFoundError(f"No metrics.json found above {source}")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8-sig"))
    depth = metrics.get("configured_depth_limit", metrics.get("depth_limit", metrics.get("depth")))
    breadth = metrics.get("configured_breadth", metrics.get("breadth"))
    if depth is None or breadth is None:
        raise ValueError(f"Missing depth/breadth in {metrics_path}")
    return int(depth), int(breadth)


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_package(repo: Path, output_dir: Path, seed: int, refresh: bool = False) -> None:
    if output_dir.exists():
        expected_parent = (repo / "auto_explore" / "eval" / "human_validation").resolve()
        if not refresh:
            raise FileExistsError(f"Output already exists: {output_dir}")
        if output_dir.parent != expected_parent or not output_dir.name.startswith("vlm_validity_"):
            raise ValueError(f"Refusing to refresh unexpected output: {output_dir}")
        shutil.rmtree(output_dir)

    rng = random.Random(seed)
    selected: list[tuple[str, Path]] = []
    pool_sizes: dict[str, int] = {}
    for app, sample_count in APP_ALLOCATION.items():
        pool = eligible_paths(repo, SOURCE_DIRS[app])
        pool_sizes[app] = len(pool)
        if len(pool) < sample_count:
            raise ValueError(f"{app}: requested {sample_count}, only {len(pool)} eligible paths")
        selected.extend((app, path) for path in rng.sample(pool, sample_count))
    rng.shuffle(selected)

    paths_dir = output_dir / "paths"
    paths_dir.mkdir(parents=True)
    manifest_rows: list[dict[str, object]] = []
    score_rows: list[dict[str, object]] = []
    for index, (app, source) in enumerate(selected, start=1):
        sample_id = f"path_{index:04d}"
        destination = paths_dir / sample_id
        copied_files = copy_review_artifacts(source, destination)
        depth, breadth = load_run_settings(source)
        (destination / "metrics.json").write_text(
            json.dumps(
                {"configured_depth_limit": depth, "configured_breadth": breadth},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        copied_files += 1
        actions = json.loads((destination / "actions.json").read_text(encoding="utf-8"))
        screenshots = [file for file in destination.iterdir() if NUMBERED_IMAGE.fullmatch(file.name)]
        manifest_rows.append(
            {
                "sample_id": sample_id,
                "app": app,
                "source_relative_path": source.relative_to(repo).as_posix(),
                "action_count": int(actions.get("action_count", len(actions.get("actions", [])))),
                "screenshot_count": len(screenshots),
                "configured_depth_limit": depth,
                "configured_breadth": breadth,
                "copied_file_count": copied_files,
            }
        )
        score_rows.append(
            {
                "sample_id": sample_id,
                "task_semantic_reasonableness_score": "",
                "trajectory_completeness_score": "",
                "image_coherence_score": "",
                "task_operation_match_score": "",
            }
        )

    write_csv(
        output_dir / "sample_manifest.csv",
        [
            "sample_id",
            "app",
            "source_relative_path",
            "action_count",
            "screenshot_count",
            "configured_depth_limit",
            "configured_breadth",
            "copied_file_count",
        ],
        manifest_rows,
    )
    write_csv(
        output_dir / "human_scores.csv",
        [
            "sample_id",
            "task_semantic_reasonableness_score",
            "trajectory_completeness_score",
            "image_coherence_score",
            "task_operation_match_score",
        ],
        score_rows,
    )
    (output_dir / "sampling_config.json").write_text(
        json.dumps(
            {
                "seed": seed,
                "sample_count": len(selected),
                "sampling": "balanced stratified random sample of complete trajectories",
                "allocation": APP_ALLOCATION,
                "eligible_pool_sizes": pool_sizes,
                "copied_artifacts": [
                    "actions.json",
                    "react.json",
                    "minimal metrics.json",
                    "trace_meta.json when present",
                    "numbered screenshots",
                    "click-point screenshots",
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (output_dir / "README.md").write_text(
        """# VLM 裁判人工有效性验证样本

本目录包含使用固定随机种子抽取的 50 条完整轨迹，评分顺序已打乱。
`human_scores.csv` 刻意不包含任何 VLM 分数，人工评分完成前不要查看自动裁判结果。

## 评分方法

逐个查看 `path_XXXX` 目录中的 `actions.json`、数字编号截图以及对应的
`N_click_point.jpg`，然后在 `human_scores.csv` 中填写 1--10 的整数分数。

- `task_semantic_reasonableness_score`：轨迹能否自然概括成一个具体、合理的主流用户任务；
  强行拼接的描述、无关动作列表和重复导航应扣分。
- `trajectory_completeness_score`：轨迹是否到达了与推断任务相符、可辩护的结束状态。
- `image_coherence_score`：相邻截图是否构成动作执行后合理、连续的界面变化。
- `task_operation_match_score`：动作描述、点击坐标和目标控件是否匹配。

统一评分锚点：1--2=无效，3--4=存在严重问题，5--6=部分成立，7--8=基本有效，
9--10=清晰且高质量。人工评分结束前无需打开 `sample_manifest.csv`。

## 推荐统计

将完整性、图像连贯性和任务--操作匹配三个共享维度取均值，作为主要人工综合分；
与 VLM correctness score 同时计算 Pearson r、Spearman rho 和 95% 置信区间，
并报告逐维度相关性。任务语义合理性应作为独立的构念效度结果，除非同步修改自动指标定义。

正式论文最好由两名标注者独立评分，先报告标注者间一致性，再平均两人的分数。
只有一名标注者的 50 条结果应表述为 pilot validation。
""",
        encoding="utf-8",
    )

    assert len(manifest_rows) == 50
    assert len({row["sample_id"] for row in manifest_rows}) == 50
    assert all((paths_dir / str(row["sample_id"]) / "actions.json").exists() for row in manifest_rows)
    print(f"Wrote {len(manifest_rows)} trajectories to {output_dir}")


def main() -> None:
    repo = Path(__file__).resolve().parents[2]
    default_output = repo / "auto_explore" / "eval" / "human_validation" / f"vlm_validity_50_seed{SEED}"
    parser = argparse.ArgumentParser(description="Create a blinded human-validation trajectory sample")
    parser.add_argument("--output_dir", type=Path, default=default_output)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    build_package(repo, args.output_dir.resolve(), args.seed, args.refresh)


if __name__ == "__main__":
    main()
