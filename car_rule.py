from __future__ import annotations

import argparse
import csv
import itertools
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

FEATURES = ("buying", "maint", "doors", "persons", "lug_boot", "safety")
CLASSES = ("unacc", "acc", "good", "vgood")
CLASS_ORDER = {label: index for index, label in enumerate(CLASSES)}

# One literal is a feature=value test. Conjunctions form interpretable rules.
Literal = tuple[str, str]
Rule = tuple[tuple[Literal, ...], str]
Row = dict[str, str]


def load_data(path: Path) -> list[tuple[Row, str]]:
    """Read the headerless UCI file and validate its seven fields."""
    records: list[tuple[Row, str]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, fields in enumerate(csv.reader(stream), start=1):
            if not fields:
                continue
            fields = [field.strip() for field in fields]
            if len(fields) != 7:
                raise ValueError(f"Line {line_number}: expected 7 fields, found {len(fields)}")
            row = dict(zip(FEATURES, fields[:6]))
            label = "vgood" if fields[6] == "vgood" else fields[6]
            if label not in CLASSES:
                raise ValueError(f"Line {line_number}: unexpected class {label!r}")
            records.append((row, label))
    if not records:
        raise ValueError("The input file contains no records.")
    return records


def stratified_split(records: list[tuple[Row, str]], test_fraction: float, seed: int):
    """Deterministic per-class sampling, preserving class proportions."""
    grouped: dict[str, list[tuple[Row, str]]] = defaultdict(list)
    for record in records:
        grouped[record[1]].append(record)
    rng = random.Random(seed)
    train, test = [], []
    for label in CLASSES:
        group = grouped[label][:]
        rng.shuffle(group)
        n_test = max(1, round(len(group) * test_fraction))
        test.extend(group[:n_test])
        train.extend(group[n_test:])
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


def handcrafted_predict(row: Row) -> str:
    """Transparent domain-inspired baseline; rules are fixed before evaluation."""
    # The ordering is explicit: safety and carrying capacity take priority.
    if row["safety"] == "low" or row["persons"] == "2":
        return "unacc"
    if (row["safety"] == "high" and row["persons"] in {"4", "more"}
            and row["buying"] in {"low", "med"}
            and row["maint"] in {"low", "med"}
            and row["lug_boot"] in {"med", "big"}):
        return "vgood"
    if (row["safety"] == "high" and row["persons"] in {"4", "more"}
            and row["buying"] in {"low", "med"}):
        return "good"
    if (row["safety"] in {"med", "high"} and row["persons"] in {"4", "more"}
            and row["buying"] in {"low", "med"}
            and row["maint"] in {"low", "med"}):
        return "acc"
    return "unacc"


def all_literals(rows: Iterable[Row]) -> list[Literal]:
    values: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        for feature in FEATURES:
            values[feature].add(row[feature])
    return [(feature, value) for feature in FEATURES
            for value in sorted(values[feature])]


def matches(row: Row, conditions: tuple[Literal, ...]) -> bool:
    return all(row[feature] == value for feature, value in conditions)


def induce_rules(training: list[tuple[Row, str]], max_rules: int = 30,
                 max_conditions: int = 3, min_support: int = 3,
                 min_precision: float = 0.80) -> tuple[list[Rule], str]:
    """Greedy sequential covering with categorical conjunctions.

    At each step, choose the rule with the highest F1 for its predicted class
    among the still-uncovered training rows, subject to minimum support and
    precision. Covered rows are removed; a majority-class default handles any
    later examples not matched by an induced rule.
    """
    remaining = training[:]
    default = Counter(label for _, label in training).most_common(1)[0][0]
    literals = all_literals(row for row, _ in training)
    candidates = [combo
                  for size in range(1, max_conditions + 1)
                  for combo in itertools.combinations(literals, size)
                  if len({feature for feature, _ in combo}) == size]
    rules: list[Rule] = []

    for _ in range(max_rules):
        best = None
        best_rank = None
        for conditions in candidates:
            covered = [(row, label) for row, label in remaining if matches(row, conditions)]
            if len(covered) < min_support:
                continue
            counts = Counter(label for _, label in covered)
            predicted = max(CLASSES, key=lambda label: (counts[label], -CLASS_ORDER[label]))
            tp = counts[predicted]
            precision = tp / len(covered)
            if precision < min_precision:
                continue
            total_positive = sum(label == predicted for _, label in remaining)
            recall = tp / total_positive if total_positive else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            # Counter the dataset's strong class imbalance so the search does
            # not spend every rule on the majority class.
            score = f1 * (len(training) / total_positive) ** 0.5
            # Deterministic tie-break favours fewer conditions, then lexical order.
            rank = (score, precision, -len(conditions), tuple(conditions), predicted)
            if best is None or rank > best_rank:
                best, best_rank = (conditions, predicted, covered), rank
        if best is None:
            break
        conditions, predicted, covered = best
        rules.append((conditions, predicted))
        # Remove every row this rule matches, including any false positives,
        # because the resulting model is an ordered decision list.
        remaining = [record for record in remaining if not matches(record[0], conditions)]
        if not remaining:
            break
    return rules, default


def induced_predict(row: Row, rules: list[Rule], default: str) -> str:
    for conditions, label in rules:
        if matches(row, conditions):
            return label
    return default


def confusion_matrix(actual: list[str], predicted: list[str]) -> list[list[int]]:
    matrix = [[0 for _ in CLASSES] for _ in CLASSES]
    for truth, guess in zip(actual, predicted):
        matrix[CLASS_ORDER[truth]][CLASS_ORDER[guess]] += 1
    return matrix


def calculate_metrics(actual: list[str], predicted: list[str]) -> dict:
    matrix = confusion_matrix(actual, predicted)
    total = len(actual)
    accuracy = sum(matrix[i][i] for i in range(len(CLASSES))) / total
    per_class = {}
    f1_values, recall_values = [], []
    for i, label in enumerate(CLASSES):
        tp = matrix[i][i]
        fp = sum(matrix[row][i] for row in range(len(CLASSES)) if row != i)
        fn = sum(matrix[i][column] for column in range(len(CLASSES)) if column != i)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {"precision": precision, "recall": recall, "f1": f1,
                            "support": sum(matrix[i])}
        f1_values.append(f1)
        recall_values.append(recall)
    return {
        "accuracy": accuracy,
        "macro_f1": sum(f1_values) / len(f1_values),
        "balanced_accuracy": sum(recall_values) / len(recall_values),
        "per_class": per_class,
        "confusion_matrix": matrix,
    }


def format_rule(rule: Rule) -> str:
    conditions, label = rule
    return "IF " + " AND ".join(f"{feature}={value}" for feature, value in conditions) + f" THEN {label}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Path to car.data")
    parser.add_argument("--output", type=Path, default=Path("results"), help="Output directory")
    parser.add_argument("--test-fraction", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 0 < args.test_fraction < 1:
        parser.error("--test-fraction must be between 0 and 1")

    data = load_data(args.data)
    train, test = stratified_split(data, args.test_fraction, args.seed)
    learned_rules, default = induce_rules(train)
    actual = [label for _, label in test]
    predictions = {
        "handcrafted": [handcrafted_predict(row) for row, _ in test],
        "induced": [induced_predict(row, learned_rules, default) for row, _ in test],
    }
    results = {
        "dataset_records": len(data), "train_records": len(train), "test_records": len(test),
        "class_order": list(CLASSES), "split": "stratified hold-out",
        "test_fraction": args.test_fraction, "random_seed": args.seed,
        "algorithms": {
            "handcrafted": calculate_metrics(actual, predictions["handcrafted"]),
            "induced": calculate_metrics(actual, predictions["induced"]),
        },
        "induced_rule_count": len(learned_rules), "induced_default_class": default,
        "induced_rules": [format_rule(rule) for rule in learned_rules],
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    with (args.output / "confusion_matrices.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["algorithm", "actual\\predicted", *CLASSES])
        for name, metrics in results["algorithms"].items():
            for label, row in zip(CLASSES, metrics["confusion_matrix"]):
                writer.writerow([name, label, *row])
    (args.output / "induced_rules.txt").write_text(
        "\n".join([*(format_rule(rule) for rule in learned_rules), f"DEFAULT THEN {default}"]) + "\n",
        encoding="utf-8")

    print(f"Records: {len(data)} (train={len(train)}, test={len(test)})")
    print(f"Split: stratified {1-args.test_fraction:.0%}/{args.test_fraction:.0%}; seed={args.seed}")
    for name, metrics in results["algorithms"].items():
        print(f"{name}: accuracy={metrics['accuracy']:.4f}, macro-F1={metrics['macro_f1']:.4f}, "
              f"balanced-accuracy={metrics['balanced_accuracy']:.4f}")
    print(f"Induced rules: {len(learned_rules)} (default={default})")
    print(f"Results written to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
