#!/usr/bin/env python3
"""
Compare predictions against ground truth labels.
Usage: python evaluate.py dataset.csv houses.csv
"""

import sys
import csv


def load_truth(filename):
    """Load ground truth labels from the original dataset (Index -> House)."""
    truth = {}
    with open(filename, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            house = row.get("Hogwarts House", "").strip()
            index = row.get("Index", "").strip()
            if house and index:
                truth[index] = house
    return truth


def load_predictions(filename):
    """Load predicted labels from houses.csv (Index -> House)."""
    predictions = {}
    with open(filename, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            predictions[row["Index"].strip()] = row["Hogwarts House"].strip()
    return predictions


def main():
    if len(sys.argv) != 3:
        print("Usage: python evaluate.py dataset.csv houses.csv")
        sys.exit(1)

    truth = load_truth(sys.argv[1])
    predictions = load_predictions(sys.argv[2])

    # Only evaluate indices present in both files
    common = [idx for idx in predictions if idx in truth]
    if not common:
        print("Error: no matching indices between the two files.")
        sys.exit(1)

    correct = sum(1 for idx in common if predictions[idx] == truth[idx])
    total = len(common)
    accuracy = correct / total * 100

    print(f"Samples evaluated : {total}")
    print(f"Correct           : {correct}")
    print(f"Wrong             : {total - correct}")
    print(f"Accuracy          : {accuracy:.2f}%")

    # Per-house breakdown
    houses = sorted(set(truth.values()))
    print("\nPer-house breakdown:")
    print(f"  {'House':<15} {'Correct':>8} {'Total':>8} {'Accuracy':>10}")
    print(f"  {'-'*45}")
    for house in houses:
        house_total = sum(1 for idx in common if truth[idx] == house)
        house_correct = sum(1 for idx in common if truth[idx] == house and predictions[idx] == house)
        pct = house_correct / house_total * 100 if house_total else 0
        print(f"  {house:<15} {house_correct:>8} {house_total:>8} {pct:>9.2f}%")


if __name__ == "__main__":
    main()