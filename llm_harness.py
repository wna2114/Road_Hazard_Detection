"""
CSC211 Lab 8 was used as a template for writing this test harness for prompting an LLM.

Citations:
Zhang, L. (2026). Lab 8: Lab 8 [Worksheet]. University of Toronto Mississauga.
"""

import ollama
import csv
import json
import random
import sys
import time
from pathlib import Path

IMAGE_ROOT = Path("split_data")
LABELS = ["pothole", "open_manhole", "crack", "good_road"]
MODEL = "gemma4:e4b"
OPTIONS = {
    "temperature": 0,  # always choose the most likely next token, so runs are repeatable
    "seed": 0,
    "num_ctx": 8192,   # the context window, in tokens (images use many of them)
}
# structures the output of the AI response
# The JSON structure the model must answer in: exactly one of the labels.
SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {
            "type": "string"
        },
        "label": {
            "type": "string",
            "enum": LABELS
        }
    },
    "required": ["reason", "label"]
}

# Develop prompts on a fixed random subset of the training set.
N_TRAIN = 50
# Used for the LLM to compare the response
FEWSHOT = {
    "v2": [("01059.jpg", "open_manhole"),
           ("554.jpg", "crack")],
    "v3": [("01059.jpg", "open_manhole"),
           ("554.jpg", "crack"), ("130.jpg", "pothole"), ("7719.jpg", "good_road")]
}
FEWSHOT_IDS = sorted({ex_id for exs in FEWSHOT.values() for ex_id, _ in exs})

# One entry per prompt version. {review} is replaced by each review.
# Write the change and the hypothesis BEFORE running a new version.
BASE = """<task>
Classify the road hazard on the road if any exist.
</task>

<labels>
good_road
open_manhole
pothole
crack
</labels>

Answer with exactly one of the labels."""

PROMPTS = {
    "v0": """<task>
Classify the road hazardous condition in the image.
</task>

<labels>
good_road
open_manhole
pothole
crack
</labels>

Answer with exactly one of the labels.""",

    "v1": """<task>
Classify the road hazardous conditions in the image, if any exist.
</task>

<labels>
good_road
open_manhole
pothole
crack
</labels>
Answer with exactly one of the labels.""",
    "v2": """<task>
Look carefully at the image.

First identify any visible road damage.

Then choose the best label.
</task>

<labels>
good_road: No visible damage
open_manhole: A circular uncovered manhole opening
pothole: a hole or depression in the road
crack: Long fracture lines in the pavement
</labels>
Return JSON in this format:

{
  "reason": "brief explanation",
  "label": "one label"
}""",

    "v3": """<task>
Classify the road image into one category.

good_road:
No visible damage. Surface is smooth and safe.

crack:
Long narrow fracture lines on the road surface.

pothole:
A deep hole or depression in the pavement.

open_manhole:
A missing manhole cover exposing a circular opening.
</task>

<labels>
good_road
open_manhole
pothole
crack
</labels>
Return JSON in this format:

{
  "reason": "brief explanation",
  "label": "one label"
}""",

}


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def image_path(split, image_id):
    return str(IMAGE_ROOT / split/ "images"/ image_id)

def parse_label(text):

    try:
        data = json.loads(text)
        answer = data["label"]

    except (json.JSONDecodeError,
            KeyError,
            TypeError):

        answer = text.strip().strip('"').lower()

    return answer if answer in LABELS else None

def predict(version, path):
    """Ask the model about one image. Returns (prediction, response, seconds).
       The prediction is None if the output is not one of the labels."""
    prompt = PROMPTS[version]
    messages = []
    reason_map = {
        "open_manhole":
            "A circular uncovered opening is visible in the road.",

        "crack":
            "Long narrow fractures are visible on the pavement.",

        "pothole":
            "A hole or depression is visible in the road surface.",

        "good_road":
            "The road surface appears smooth with no visible damage."
    }
    # few-shot examples: each is an earlier turn with its image and the correct answer
    for ex_id, ex_label in FEWSHOT.get(version, []):
        messages.append({"role": "user",
                         "content": prompt,
                        "images": [image_path("train", ex_id)]})
        messages.append({
            "role": "assistant",
            "content": json.dumps({
                "reason": reason_map[ex_label],
                "label": ex_label
            })
        })

    messages.append({"role": "user", "content": prompt, "images": [path]})

    start = time.perf_counter()
    response = ollama.chat(
        model=MODEL,
        messages=messages,
        format=SCHEMA,
        options=OPTIONS,
    )

    seconds = time.perf_counter() - start
    return parse_label(response.message.content), response, seconds


def run(version, rows, out_file, split):
    """Run one prompt on every row, and save every response to out_file.
    The first line of out_file records the setup. If out_file already has the
    outputs for exactly this setup and these rows, they are loaded instead."""
    prompt = PROMPTS[version]
    setup = json.loads(json.dumps({"model": MODEL, "schema": SCHEMA, "options": OPTIONS,
                                   "prompt": prompt, "fewshot": FEWSHOT.get(version, [])}))
    if Path(out_file).exists():
        with open(out_file, encoding="utf-8") as f:
            lines = [json.loads(line) for line in f if line.strip()]
        if lines and lines[0] == setup and [r["id"] for r in lines[1:]] == [row["filename"] for row in rows]:
            print(f"\n{version}: nothing changed, so using the saved outputs in {out_file}")
            return lines[1:]

    print(f"\n===== {version}: the exact prompt for {rows[0]['filename']} =====")
    for ex_id, ex_label in FEWSHOT.get(version, []):
        print(f"[example image {ex_id}] -> {ex_label}")
    print(f"[image {rows[0]['filename']}]")
    print(prompt)
    print("=====")
    results = []
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(json.dumps(setup) + "\n")
        for row in rows:
            prediction, response, seconds = predict(version, image_path(split, row["filename"]))
            result = {
                "id": row["filename"],
                "prediction": prediction,
                "raw": response.message.content,
                "seconds": round(seconds, 2),
                "prompt_tokens": response.prompt_eval_count,
            }
            f.write(json.dumps(result) + "\n")
            results.append(result)
            print(f"{row['filename']}: {prediction or 'INVALID'}  "
                  f"({seconds:.1f} s, {response.prompt_eval_count} prompt tokens)")
    return results


def training_subset():
    """The same N_TRAIN training images every time, without the few-shot examples."""
    rows = [row for row in read_csv("C:/Users/wania/Desktop/csc211/split_data/ground_truth_train.csv") if row["filename"] not in FEWSHOT_IDS]
    return random.Random(0).sample(rows, min(N_TRAIN, len(rows)))


def compare(versions, rows, split):
    """Score each version on the same rows, and list fixes and breaks vs. the first version."""
    unknown = [v for v in versions if v not in PROMPTS]
    if unknown:
        sys.exit(f"No such prompt(s) in PROMPTS: {unknown}")
    Path("demo/runs").mkdir(parents= True, exist_ok=True)
    correct = {}  # version -> [True/False for each review]
    for version in versions:
        results = run(version, rows, f"demo/runs/{version}_{split}.jsonl", split)
        correct[version] = [r["prediction"] == row["ground_truth"] for r, row in zip(results, rows)]
        invalid = sum(r["prediction"] is None for r in results)
        seconds = sum(r["seconds"] for r in results) / len(results)
        print(f"{version}: accuracy {sum(correct[version]) / len(rows):.3f} on {len(rows)} {split} reviews, "
              f"{invalid} invalid, {seconds:.1f} s per review")

    # Fixes and breaks: reviews that became right or wrong, compared with the first version.
    print()
    base = versions[0]
    for version in versions[1:]:
        pairs = list(zip(rows, correct[base], correct[version]))
        fixes = [row["filename"] for row, old, new in pairs if new and not old]
        breaks = [row["filename"] for row, old, new in pairs if old and not new]
        print(f"{version} vs. {base}: fixes {fixes or 'none'}, breaks {breaks or 'none'}")


def test(version):
    """Run ONCE, with the version chosen on the validation set. The test labels are never read."""
    rows = read_csv("C:/Users/wania/Desktop/csc211/split_data/ground_truth_test.csv")
    Path("demo/runs").mkdir(parents=True, exist_ok=True)
    results = run(version, rows, f"demo/runs/{version}_test.jsonl", "test")
    with open("demo/llm.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Example ID", "LLM Prediction"])
        for r in results:
            writer.writerow([r["id"], r["prediction"] or "INVALID"])
    print(f"\nWrote {len(results)} predictions to demo/llm.csv.")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        compare(list(PROMPTS), training_subset(), "train")
    elif len(sys.argv) >= 3 and sys.argv[1] == "val":
        compare(sys.argv[2:], read_csv("C:/Users/wania/Desktop/csc211/split_data/ground_truth_valid.csv"), "val")

    elif len(sys.argv) == 3 and sys.argv[1] == "test":
         test(sys.argv[2])
    else:
        sys.exit(__doc__)
