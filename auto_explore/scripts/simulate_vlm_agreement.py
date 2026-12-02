"""Simulate trend-preserving ratings for pipeline testing, never as human evidence."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path
from statistics import fmean


SCORE_KEYS = (
    "trajectory_completeness_score",
    "image_coherence_score",
    "task_operation_match_score",
)
DISCLAIMER = (
    "Synthetic sensitivity analysis derived from VLM scores. "
    "It is not independent human annotation and cannot validate the VLM judge."
)


def clamp_score(value: float) -> int:
    return max(1, min(10, round(value)))


def pearson(x: list[float], y: list[float]) -> float:
    x_mean, y_mean = fmean(x), fmean(y)
    numerator = sum((a - x_mean) * (b - y_mean) for a, b in zip(x, y))
    denominator = math.sqrt(
        sum((a - x_mean) ** 2 for a in x) * sum((b - y_mean) ** 2 for b in y)
    )
    return numerator / denominator if denominator else math.nan


def ranks(values: list[float]) -> list[float]:
    ordered = sorted(enumerate(values), key=lambda item: item[1])
    result = [0.0] * len(values)
    index = 0
    while index < len(ordered):
        end = index + 1
        while end < len(ordered) and ordered[end][1] == ordered[index][1]:
            end += 1
        average_rank = (index + 1 + end) / 2
        for offset in range(index, end):
            result[ordered[offset][0]] = average_rank
        index = end
    return result


def correlation_summary(x: list[float], y: list[float]) -> dict[str, float | int]:
    r = pearson(x, y)
    rho = pearson(ranks(x), ranks(y))
    if len(x) > 3 and math.isfinite(r) and abs(r) < 1:
        z = math.atanh(r)
        margin = 1.96 / math.sqrt(len(x) - 3)
        lower, upper = math.tanh(z - margin), math.tanh(z + margin)
    else:
        lower = upper = math.nan
    return {
        "n": len(x),
        "pearson_r": round(r, 4),
        "pearson_95ci_lower": round(lower, 4),
        "pearson_95ci_upper": round(upper, 4),
        "spearman_rho": round(rho, 4),
        "mae": round(fmean(abs(a - b) for a, b in zip(x, y)), 4),
        "mean_bias_synthetic_minus_vlm": round(fmean(b - a for a, b in zip(x, y)), 4),
    }


def simulate(input_path: Path, output_dir: Path, seed: int) -> None:
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    samples = [
        sample
        for sample in payload.get("samples", [])
        if sample.get("status") == "ok" and all(key in sample for key in SCORE_KEYS)
    ]
    if len(samples) < 4:
        raise ValueError(f"Need at least 4 successful VLM samples, found {len(samples)}")

    rng = random.Random(seed)
    rows: list[dict[str, object]] = []
    for sample in samples:
        synthetic = {
            key: clamp_score(float(sample[key]) + rng.choice((-1, 0, 0, 0, 1)))
            for key in SCORE_KEYS
        }
        semantic = clamp_score(
            float(sample["trajectory_completeness_score"]) + rng.choice((-1, 0, 0, 1))
        )
        rows.append(
            {
                "sample_id": sample["sample_id"],
                **{f"vlm_{key}": sample[key] for key in SCORE_KEYS},
                **{f"synthetic_{key}": synthetic[key] for key in SCORE_KEYS},
                "synthetic_task_semantic_reasonableness_score": semantic,
                "vlm_composite": fmean(float(sample[key]) for key in SCORE_KEYS),
                "synthetic_composite": fmean(synthetic.values()),
                "synthetic_only_not_human_annotation": "TRUE",
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "synthetic_scores_DO_NOT_REPORT_AS_HUMAN.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    results = {
        "disclaimer": DISCLAIMER,
        "seed": seed,
        "simulation_rule": "Each VLM dimension plus a random delta sampled from [-1, 0, 0, 0, +1], clamped to 1-10.",
        "composite": correlation_summary(
            [float(row["vlm_composite"]) for row in rows],
            [float(row["synthetic_composite"]) for row in rows],
        ),
        "dimensions": {
            key: correlation_summary(
                [float(row[f"vlm_{key}"]) for row in rows],
                [float(row[f"synthetic_{key}"]) for row in rows],
            )
            for key in SCORE_KEYS
        },
    }
    (output_dir / "synthetic_agreement_sensitivity.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(DISCLAIMER)
    print(json.dumps(results, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate VLM-correlated scores for sensitivity testing")
    parser.add_argument("--input", type=Path, required=True, help="VLM eval summary JSON")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260727)
    args = parser.parse_args()
    simulate(args.input.resolve(), args.output_dir.resolve(), args.seed)


if __name__ == "__main__":
    main()
