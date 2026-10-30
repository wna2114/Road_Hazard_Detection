""" Professor Lisa's Lab 4, Week 4 worksheet was used as a reference
to calculate the F1-score, Precision and Recall
Citation: University of Toronto. (2026). Lab 4 worksheet [Course worksheet]

"""

import csv
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Read all three CSV files
human_row = []
symbolic_row = []
ground_truth_row = []

with open(r"C:\Users\wania\Desktop\csc211\group_2205\split_data\human_eval.csv",
          "r", newline="", encoding="utf-8-sig") as a:
    human_row = list(csv.DictReader(a))

with open(r"C:\Users\wania\Desktop\csc211\group_2205\split_data\symbolic_eval.csv",
          "r", newline="", encoding="utf-8-sig") as b:
    symbolic_row = list(csv.DictReader(b))

with open(r"C:\Users\wania\Desktop\csc211\group_2205\split_data\ground_truth_test.csv",
          "r", newline="", encoding="utf-8-sig") as c:
    ground_truth_row = list(csv.DictReader(c))

# Standardize labels
def clean_label(label):
    return label.strip().lower().replace(" ", "_")

# Match each Example ID to its ground-truth label
ground_truth = {}

for row in ground_truth_row:
    example_id = row["Example ID"].strip()
    ground_truth[example_id] = clean_label(row["ground_truth"])

# Evaluate human and symbolic predictions
def evaluate(name, predictions, prediction_column):
    y_true = []
    y_pred = []
    matched_ids = set()

    for row in predictions:
        example_id = row["Example ID"].strip()

        if example_id in ground_truth and example_id not in matched_ids:
            matched_ids.add(example_id)
            y_true.append(ground_truth[example_id])
            y_pred.append(clean_label(row[prediction_column]))

    # helps make sure all images were taken into account
    print("\n" + name)
    print("Images matched:", len(y_true))

    if len(y_true) == 0:
        print("No matching Example IDs found.")
        return

    # the classes that appear in the ground truth
    labels = sorted(set(y_true))

    # accuracy is a secondary metric
    print("Accuracy:", round(accuracy_score(y_true, y_pred), 3))

    # precision, recall and F1 score are primary metrics, one value per class
    precision = precision_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    recall = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    f1 = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)

    for i, label in enumerate(labels):
        print(label)
        print("  Precision:", round(precision[i], 3))
        print("  Recall:", round(recall[i], 3))
        print("  F1 score:", round(f1[i], 3))

# Run both evaluations
evaluate("Human Baseline", human_row, "Human Label")
evaluate("Symbolic AI", symbolic_row, "Algorithmic Prediction")