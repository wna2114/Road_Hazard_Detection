"""

CSC211 Symbolic AI Code for Hazardous Road Conditions


Professor Lisa's slideshows were used as guidance to starting the code.
Additionally, Claude was used to give a template of the code.

Citations:
Zhang, L. (2026). Week 3 slideshow: Working with images [Lecture slides]. University of Toronto Mississauga.
Zhang, L. (2026). Week 3: Line and circle detection [Lecture slides]. University of Toronto Mississauga
"""

import cv2
import numpy as np
import pandas as pd
from pathlib import Path


# first we will define our 4 classification categories
CRACKS = "cracks"
GOOD_ROAD = "good_road"
OPEN_MANHOLE = "open_manhole"
POTHOLE = "pothole"

CATEGORIES = [CRACKS, GOOD_ROAD, OPEN_MANHOLE, POTHOLE]

# the class names used inside the ground truth CSV files -> our categories
NAME_TO_LABEL = {
    "cracks": CRACKS,
    "good_road": GOOD_ROAD,
    "open_manhole": OPEN_MANHOLE,
    "pothole": POTHOLE,
}


# folders and files to help load multiple images
MAIN_DIR = Path(__file__).resolve().parent / "split_data"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
EVAL_OUT = Path("eval/algorithmic.csv")
CACHE = Path("features_cache_v3.csv")

# thresholds used by predict(). These are frozen now as we are done testing.
T = {
    "dark_pixel": 65,      # gray value <= this counts as a dark pixel (used in features)
    # good road: lane lines / road edges, and more colourful than cracked asphalt
    "road_lines": 8,       # more long straight segments than this -> good road
    "road_sat": 0.2406,      # average saturation above this -> good road (a little evidence)
    # manhole: brownish (rust/dirt), dark blob near the image centre, big dark blob
    "manhole_brown": 0.1161,   # brown pixel fraction above this -> manhole
    "manhole_center": 0.1568,  # dark blob closer to the centre than this -> manhole
    "manhole_blob": 0.2965,    # largest dark blob above this -> manhole
    # cracks: flat, low-contrast, rough grey asphalt
    "crack_contrast": 0.1389,  # contrast BELOW this -> cracks
    "crack_texture": 5.5133,    # texture ABOVE this -> cracks
}

RESIZE_WIDTH = 320  # resize every image to this width so sizes are comparable
FEATURES = ["dark_ratio", "dark_blob", "edge_density", "line_count", "n_circles",
            "brightness", "contrast", "saturation", "brown_ratio", "texture",
            "blob_solidity", "blob_center_dist"]


def load_labels(split):
    """Read ground_truth_<split>.csv and return a dict {image filename: category}.

    The CSV has a header row with the columns: filename, image_path, class_id, ground_truth.
    """
    path = MAIN_DIR / f"ground_truth_{split}.csv"
    table = pd.read_csv(path, sep=None, engine="python")  # sep=None: detects tab or comma
    labels = {}
    for file, name in zip(table["filename"], table["ground_truth"]):
        category = NAME_TO_LABEL.get(str(name).strip().lower())
        if category is None:
            print(f"warning: unknown class name '{name}' in {path.name}")
        labels[str(file).strip()] = category
    return labels


def list_examples(folders, use_labels=True):
    """Return a list of (example_id, image path, true label, split name).

    Input: folders - list of Path (e.g. train/, valid/).
    The true label comes from the ground truth CSV; it is None if the image has no row
    (or if use_labels is False, which the final test run uses).
    """
    examples = []
    for folder in folders:
        if not folder.exists():
            print(f"warning: {folder} does not exist")
            continue
        labels = load_labels(folder.name) if use_labels else {}
        for path in sorted(folder.rglob("*")):
            if path.suffix.lower() in IMAGE_EXTENSIONS:
                examples.append((path.stem, path, labels.get(path.name), folder.name))
    return examples


def load_image(path):
    """Read an image with OpenCV (BGR) and resize it to RESIZE_WIDTH wide."""
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"The image could not be read: {path}")
    scale = RESIZE_WIDTH / image.shape[1]
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def features(image):
    """Measure one BGR image. Output: dict with the numbers listed in FEATURES."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # feature 1: fraction of very dark pixels (holes cast shadow)
    dark_mask = (gray <= T["dark_pixel"]).astype(np.uint8)
    dark_ratio = float(dark_mask.mean())

    # feature 2: size of the LARGEST connected dark blob, as a fraction of the image.
    # Opening removes tiny dark specks, so scattered shadows do not count as a hole.
    opened = cv2.morphologyEx(dark_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    count, _, stats, centroids = cv2.connectedComponentsWithStats(opened)
    if count > 1:  # component 0 is the background, so skip it
        areas = stats[1:, cv2.CC_STAT_AREA]
        k = int(np.argmax(areas)) + 1  # index of the largest blob
        dark_blob = float(areas.max() / dark_mask.size)
        # how much of its bounding box the blob fills (a circle is about 0.78, a thin line is low)
        box = stats[k, cv2.CC_STAT_WIDTH] * stats[k, cv2.CC_STAT_HEIGHT]
        blob_solidity = float(areas.max() / box)
        # distance of the blob centre from the image centre (0 = centred, 0.5 = far corner)
        height, width = gray.shape
        cx, cy = centroids[k]
        blob_center_dist = float(np.hypot(cx - width / 2, cy - height / 2) / np.hypot(width, height))
    else:
        dark_blob, blob_solidity, blob_center_dist = 0.0, 0.0, 0.5

    # colour and texture measurements (0-1 scale for the colour ones)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    brightness = float(gray.mean()) / 255
    contrast = float(gray.std()) / 255
    saturation = float(hsv[:, :, 1].mean()) / 255
    # brownish / orange-yellow pixels (dirt, rust, wet clay)
    hue, sat = hsv[:, :, 0], hsv[:, :, 1]
    brown_ratio = float(np.mean((hue >= 5) & (hue <= 25) & (sat > 60)))
    # variance of the Laplacian = how rough / detailed the surface is
    texture = float(cv2.Laplacian(gray, cv2.CV_64F).var()) / 1000

    # feature 3: fraction of pixels that are Canny edges. Blurring first and using
    # higher thresholds (100, 200) ignores fine asphalt texture.
    smooth = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(smooth, 100, 200)
    edge_density = float(np.mean(edges > 0))

    # feature 4: number of LONG straight edge segments (cracks are long and thin)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=50,
                            minLineLength=60, maxLineGap=5)
    line_count = 0 if lines is None else len(lines)

    # feature 5: number of STRONG circles (manholes). A higher param2 than before
    # means only clear circles are counted instead of almost everything.
    blurred = cv2.medianBlur(gray, 5)
    circles = cv2.HoughCircles(
        blurred, cv2.HOUGH_GRADIENT, dp=1, minDist=50,
        param1=100, param2=70, minRadius=25, maxRadius=150,
    )
    n_circles = 0 if circles is None else circles.shape[1]

    return {"dark_ratio": dark_ratio, "dark_blob": dark_blob,
            "edge_density": edge_density, "line_count": line_count,
            "n_circles": n_circles, "brightness": brightness, "contrast": contrast,
            "saturation": saturation, "brown_ratio": brown_ratio, "texture": texture,
            "blob_solidity": blob_solidity, "blob_center_dist": blob_center_dist}


def predict(image_features):
    """Pick one category from the features using hand-written scoring rules."""
    scores = {category: 0.0 for category in CATEGORIES}
    # fallback when no rule fires: guess the most common class in the training data
    scores[POTHOLE] = 0.5

    # Rule 1: lane lines / road edges (and some colour) -> good road
    if image_features["line_count"] > T["road_lines"]:
        scores[GOOD_ROAD] += 3
    if image_features["saturation"] > T["road_sat"]:
        scores[GOOD_ROAD] += 1

    # Rule 2: manhole = brownish pixels, dark blob near the centre, big dark blob
    if image_features["brown_ratio"] > T["manhole_brown"]:
        scores[OPEN_MANHOLE] += 2
    if image_features["blob_center_dist"] < T["manhole_center"]:
        scores[OPEN_MANHOLE] += 2
    if image_features["dark_blob"] > T["manhole_blob"]:
        scores[OPEN_MANHOLE] += 1

    # Rule 3: cracks = flat (low contrast) and rough (high texture) grey asphalt
    if image_features["contrast"] < T["crack_contrast"]:
        scores[CRACKS] += 2
    if image_features["texture"] > T["crack_texture"]:
        scores[CRACKS] += 2

    # highest score wins; ties go to the earliest category in CATEGORIES
    return max(scores, key=scores.get)


def predict_df(df, t):
    """The same rules as predict(), applied to a whole table at once (for fast tuning)."""
    s = pd.DataFrame(0.0, index=df.index, columns=CATEGORIES)
    s[POTHOLE] = 0.5
    s[GOOD_ROAD] += 3 * (df["line_count"] > t["road_lines"]) + 1 * (df["saturation"] > t["road_sat"])
    s[OPEN_MANHOLE] += (2 * (df["brown_ratio"] > t["manhole_brown"])
                        + 2 * (df["blob_center_dist"] < t["manhole_center"])
                        + 1 * (df["dark_blob"] > t["manhole_blob"]))
    s[CRACKS] += 2 * (df["contrast"] < t["crack_contrast"]) + 2 * (df["texture"] > t["crack_texture"])
    return s.idxmax(axis=1)


def run(examples):
    """Compute the features of every example. Output: DataFrame (id + the features)."""
    rows = []
    for i, (example_id, path, label, split) in enumerate(examples, 1):
        if i % 50 == 0:
            print(f"{i}/{len(examples)}", flush=True)
        rows.append({"id": example_id, **features(load_image(path))})
    return pd.DataFrame(rows)


def load_dev_features(examples):
    """Return the features for train+valid, reusing the saved cache when it still matches."""
    if CACHE.exists():
        cached = pd.read_csv(CACHE)
        if cached["id"].astype(str).tolist() == [e[0] for e in examples]:
            return cached[["id"] + FEATURES]
        print("cache does not match the image list; recomputing...")
    results = run(examples)
    results.to_csv(CACHE, index=False)
    return results


def tune(results):
    """Random search for thresholds: pick the best on TRAIN, then report accuracy on VALID."""
    rng = np.random.default_rng(0)
    train = results[results["split"] == "train"]
    valid = results[results["split"] == "valid"]

    # which feature each threshold is compared with
    feature_of = {
        "road_lines": "line_count",
        "road_sat": "saturation",
        "manhole_brown": "brown_ratio",
        "manhole_center": "blob_center_dist",
        "manhole_blob": "dark_blob",
        "crack_contrast": "contrast",
        "crack_texture": "texture",
    }
    # plausible range of each threshold = 5th to 95th percentile of its feature in TRAIN
    ranges = {name: train[col].quantile([0.05, 0.95]).values for name, col in feature_of.items()}

    def candidates(name):
        """Values to try for one threshold."""
        low, high = ranges[name]
        if name == "road_lines":  # a count, so whole numbers only
            return np.arange(max(1, int(low)), max(2, int(high)) + 1)
        return np.linspace(low, high, 40)

    def train_accuracy(t):
        return (predict_df(train, t) == train["true_label"]).mean()

    # start from the current values in T, then try 3000 random combinations
    best_t = {name: T[name] for name in feature_of}
    best_acc = train_accuracy(best_t)
    for _ in range(3000):
        t = {name: rng.choice(candidates(name)) for name in feature_of}
        acc = train_accuracy(t)
        if acc > best_acc:
            best_t, best_acc = t, acc

    # then fine-tune: change one threshold at a time, keep any change that helps; repeat 3 times
    for _ in range(3):
        for name in feature_of:
            for value in candidates(name):
                t = {**best_t, name: value}
                acc = train_accuracy(t)
                if acc > best_acc:
                    best_t, best_acc = t, acc

    valid_pred = predict_df(valid, best_t)
    print("\n--- threshold search (fit on train only) ---")
    print(f"best train accuracy: {best_acc:.3f}")
    print(f"valid accuracy with those thresholds: {(valid_pred == valid['true_label']).mean():.3f}")
    print("paste into T:", {k: round(float(v), 4) for k, v in best_t.items()})
    print(pd.crosstab(valid["true_label"], valid_pred).to_string())

def predict_image(path):
    """Run the entire program on one image (inference). Returns the predicted category."""
    image = load_image(path)
    measured = features(image)
    print(measured)
    return predict(measured)

# def develop():
#     """Development mode: train + valid only. Prints accuracy against the ground truth CSVs."""
#     examples = list_examples([MAIN_DIR / "train", MAIN_DIR / "valid"])
#     if not examples:
#         print("No images found. Check MAIN_DIR.")
#         return
#
#     results = load_dev_features(examples)
#     results["true_label"] = [e[2] for e in examples]  # from the ground truth CSVs
#     results["split"] = [e[3] for e in examples]
#     print(f"loaded {len(results)} images")
#
#     results = results.dropna(subset=["true_label"]).copy()
#     print(f"{len(results)} of them have a ground truth label")
#     if results.empty:
#         print("No labels matched. Check the CSV file names and the image file names.")
#         return
#
#     # average and median of each feature per true class: if two classes look the same
#     # here, no rule can tell them apart, so look for a different feature
#     print("\nmean of each feature per class:")
#     print(results.groupby("true_label")[FEATURES].mean().round(3).to_string())
#     print("\nmedian of each feature per class:")
#     print(results.groupby("true_label")[FEATURES].median().round(3).to_string())
#
#     results["prediction"] = results.apply(predict, axis=1)
#     correct = results["true_label"] == results["prediction"]
#     print(f"\naccuracy (train + valid): {correct.mean():.3f}")
#     print(results.assign(correct=correct).groupby("split")["correct"].mean().round(3))
#     print(pd.crosstab(results["true_label"], results["prediction"]).to_string())
#
#     tune(results)
#
#     results[["id", "prediction"]].rename(
#         columns={"id": "Example ID", "prediction": "Algorithmic Prediction"}
#     ).to_csv("train_predictions.csv", index=False)
#
#
# def final_test_run():
#     """Run ONCE on the test set and write eval/algorithmic.csv. Test labels are never read."""
#     examples = list_examples([MAIN_DIR / "test"], use_labels=False)
#     results = run(examples)
#     results["prediction"] = results.apply(predict, axis=1)
#     EVAL_OUT.parent.mkdir(exist_ok=True)
#     results[["id", "prediction"]].rename(
#         columns={"id": "Example ID", "prediction": "Algorithmic Prediction"}
#     ).to_csv(EVAL_OUT, index=False)
#     print(f"wrote {len(results)} predictions to {EVAL_OUT}")
#

if __name__ == "__main__":
    # inference code
    # the sample image must be in the same folder as this file
    print(predict_image(Path(__file__).parent / "360_F_916445076_KAGVDE2nuHOIxNARmepMJTgHQqd9Y7y0.jpg"))
    # develop()
    # final_test_run()   # uncomment ONLY for the single final run