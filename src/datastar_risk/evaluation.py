from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Optional


DEFAULT_THRESHOLDS = (0.45, 0.50, 0.65)


@dataclass(frozen=True)
class ClassificationMetrics:
    threshold: float
    accuracy: float
    balanced_accuracy: float
    precision: float
    recall: float
    f1: float
    true_positive: int
    true_negative: int
    false_positive: int
    false_negative: int


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _require_column(rows: list[dict[str, str]], column: str, source: Path) -> None:
    if not rows:
        raise ValueError(f"{source} is empty.")
    if column not in rows[0]:
        available = ", ".join(rows[0].keys())
        raise ValueError(f"Column '{column}' was not found in {source}. Available columns: {available}")


def _resolve_score_column(rows: list[dict[str, str]], requested: Optional[str]) -> str:
    if requested:
        _require_column(rows, requested, Path("predictions"))
        return requested
    for candidate in ("risk_score", "label", "score", "prediction"):
        if candidate in rows[0]:
            return candidate
    available = ", ".join(rows[0].keys())
    raise ValueError(f"Could not infer score column. Available columns: {available}")


def _parse_binary_label(value: str) -> int:
    normalized = str(value).strip().lower()
    if normalized in {"1", "1.0", "true", "yes", "manipulative", "high"}:
        return 1
    if normalized in {"0", "0.0", "false", "no", "organic", "low"}:
        return 0
    numeric = float(normalized)
    return 1 if numeric >= 0.5 else 0


def _parse_score(value: str) -> float:
    normalized = str(value).strip()
    if normalized.lower() == "manipulative":
        return 1.0
    if normalized.lower() == "organic":
        return 0.0
    return float(normalized)


def _metrics(scores_and_labels: Iterable[tuple[float, int]], threshold: float) -> ClassificationMetrics:
    tp = tn = fp = fn = 0
    for score, truth in scores_and_labels:
        prediction = 1 if score >= threshold else 0
        if prediction == 1 and truth == 1:
            tp += 1
        elif prediction == 0 and truth == 0:
            tn += 1
        elif prediction == 1 and truth == 0:
            fp += 1
        else:
            fn += 1

    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    balanced_accuracy = (recall + specificity) / 2.0
    f1 = (2.0 * precision * recall / (precision + recall)) if precision + recall else 0.0
    return ClassificationMetrics(
        threshold=threshold,
        accuracy=accuracy,
        balanced_accuracy=balanced_accuracy,
        precision=precision,
        recall=recall,
        f1=f1,
        true_positive=tp,
        true_negative=tn,
        false_positive=fp,
        false_negative=fn,
    )


def evaluate(
    predictions_csv: Path,
    answer_key_csv: Path,
    id_column: str,
    truth_column: str,
    score_column: Optional[str],
    sweep_step: float,
) -> dict[str, object]:
    prediction_rows = _read_csv(predictions_csv)
    truth_rows = _read_csv(answer_key_csv)
    _require_column(prediction_rows, id_column, predictions_csv)
    _require_column(truth_rows, id_column, answer_key_csv)
    _require_column(truth_rows, truth_column, answer_key_csv)
    resolved_score_column = _resolve_score_column(prediction_rows, score_column)

    truth_by_id = {
        row[id_column]: _parse_binary_label(row[truth_column])
        for row in truth_rows
        if str(row.get(id_column, "")).strip()
    }

    matched: list[tuple[str, float, int]] = []
    missing_truth_ids: list[str] = []
    for row in prediction_rows:
        row_id = row[id_column]
        if row_id not in truth_by_id:
            missing_truth_ids.append(row_id)
            continue
        matched.append((row_id, _parse_score(row[resolved_score_column]), truth_by_id[row_id]))

    score_label_pairs = [(score, truth) for _, score, truth in matched]
    fixed_thresholds = [_metrics(score_label_pairs, threshold) for threshold in DEFAULT_THRESHOLDS]

    if sweep_step <= 0 or sweep_step > 1:
        raise ValueError("--sweep-step must be in the range (0, 1].")
    steps = int(round(1.0 / sweep_step))
    sweep = [_metrics(score_label_pairs, min(i * sweep_step, 1.0)) for i in range(steps + 1)]
    best_by_f1 = max(sweep, key=lambda item: (item.f1, item.accuracy, item.threshold))
    best_by_accuracy = max(sweep, key=lambda item: (item.accuracy, item.f1, item.threshold))
    best_by_balanced_accuracy = max(sweep, key=lambda item: (item.balanced_accuracy, item.f1, item.threshold))

    positives = sum(1 for _, _, truth in matched if truth == 1)
    negatives = sum(1 for _, _, truth in matched if truth == 0)

    return {
        "predictions_csv": str(predictions_csv),
        "answer_key_csv": str(answer_key_csv),
        "id_column": id_column,
        "truth_column": truth_column,
        "score_column": resolved_score_column,
        "prediction_rows": len(prediction_rows),
        "answer_key_rows": len(truth_rows),
        "matched_rows": len(matched),
        "missing_truth_rows": len(missing_truth_ids),
        "truth_positive_rows": positives,
        "truth_negative_rows": negatives,
        "fixed_thresholds": [asdict(item) for item in fixed_thresholds],
        "best_by_f1": asdict(best_by_f1),
        "best_by_accuracy": asdict(best_by_accuracy),
        "best_by_balanced_accuracy": asdict(best_by_balanced_accuracy),
    }


def _print_summary(summary: dict[str, object]) -> None:
    print(f"Matched rows: {summary['matched_rows']} / {summary['answer_key_rows']}")
    print(f"Score column: {summary['score_column']}")
    print("Fixed thresholds:")
    for item in summary["fixed_thresholds"]:
        print(
            "  "
            f"threshold={item['threshold']:.2f} "
            f"accuracy={item['accuracy']:.3f} "
            f"balanced_accuracy={item['balanced_accuracy']:.3f} "
            f"f1={item['f1']:.3f} "
            f"precision={item['precision']:.3f} "
            f"recall={item['recall']:.3f} "
            f"tp={item['true_positive']} tn={item['true_negative']} "
            f"fp={item['false_positive']} fn={item['false_negative']}"
        )
    best = summary["best_by_f1"]
    print(
        "Best F1: "
        f"threshold={best['threshold']:.3f} "
        f"accuracy={best['accuracy']:.3f} "
        f"balanced_accuracy={best['balanced_accuracy']:.3f} "
        f"f1={best['f1']:.3f} "
        f"precision={best['precision']:.3f} "
        f"recall={best['recall']:.3f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate jury prediction scores against an answer key.")
    parser.add_argument("predictions_csv", type=Path, help="Prediction CSV, usually artifacts/jury_predictions_*.csv")
    parser.add_argument("answer_key_csv", type=Path, help="Answer key CSV with binary labels")
    parser.add_argument("--id-column", default="test_id", help="Shared row identifier column")
    parser.add_argument("--truth-column", default="label", help="Binary answer key label column")
    parser.add_argument("--score-column", default=None, help="Prediction score column. Defaults to risk_score or label.")
    parser.add_argument("--sweep-step", type=float, default=0.001, help="Threshold sweep step size")
    parser.add_argument("--json-output", type=Path, default=None, help="Optional path to write summary JSON")
    args = parser.parse_args()

    summary = evaluate(
        predictions_csv=args.predictions_csv,
        answer_key_csv=args.answer_key_csv,
        id_column=args.id_column,
        truth_column=args.truth_column,
        score_column=args.score_column,
        sweep_step=args.sweep_step,
    )
    _print_summary(summary)

    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Summary JSON written to: {args.json_output}")


if __name__ == "__main__":
    main()
