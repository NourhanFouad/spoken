"""Speaker-independent evaluation: dev speaker chooses, test speaker scores once."""

import json
import pathlib
import time

import numpy as np

from spoken.data import DEV_SPEAKER, TEST_SPEAKER, TRAIN_SPEAKERS, entries, load, split
from spoken.features import padded_frames, utterance_vector
from spoken.model import MLP, Majority, NearestCentroid, Softmax

CACHE = "data/features"


def build(rows, kind):
    features = []
    for row in rows:
        _, samples = load(row["path"])
        features.append(utterance_vector(samples) if kind == "stats" else padded_frames(samples))
    return np.stack(features)


def macro_f1(gold, predicted, labels=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9)):
    scores = []
    for label in labels:
        tp = int(((gold == label) & (predicted == label)).sum())
        fp = int(((gold != label) & (predicted == label)).sum())
        fn = int(((gold == label) & (predicted != label)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        scores.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return round(float(np.mean(scores)), 4)


def evaluate(model, features, labels):
    predicted = model.predict(features)
    return {"accuracy": round(float((predicted == labels).mean()), 4),
            "macro_f1": macro_f1(labels, predicted),
            "per_digit": {int(digit): round(float((predicted[labels == digit] == digit).mean()), 3)
                          for digit in range(10) if (labels == digit).any()}}


def run():
    rows = entries()
    train_rows, dev_rows, test_rows = split(rows)
    labels = {id(row): row["digit"] for row in rows}
    train_labels = np.array([row["digit"] for row in train_rows])
    dev_labels = np.array([row["digit"] for row in dev_rows])
    test_labels = np.array([row["digit"] for row in test_rows])

    cache = pathlib.Path(CACHE)
    cache.mkdir(parents=True, exist_ok=True)
    features = {}
    for kind in ("stats", "frames"):
        path = cache / ("%s.npz" % kind)
        if path.exists():
            stored = np.load(path)
            features[kind] = {"train": stored["train"], "dev": stored["dev"], "test": stored["test"]}
        else:
            features[kind] = {"train": build(train_rows, kind), "dev": build(dev_rows, kind),
                              "test": build(test_rows, kind)}
            np.savez(path, **features[kind])

    candidates = {
        "majority_class": (Majority(), "stats"),
        "nearest_centroid": (NearestCentroid(), "stats"),
        "softmax_stats": (Softmax(), "stats"),
        "softmax_frames": (Softmax(), "frames"),
        "mlp_frames": (MLP(), "frames"),
    }
    results, dev_scores, timings = {}, {}, {}
    for name, (model, kind) in candidates.items():
        started = time.time()
        model.fit(features[kind]["train"], train_labels)
        timings[name] = round(time.time() - started, 1)
        dev_scores[name] = evaluate(model, features[kind]["dev"], dev_labels)["accuracy"]
    chosen = max(dev_scores, key=dev_scores.get)
    for name, (model, kind) in candidates.items():
        results[name] = {"dev_accuracy": dev_scores[name],
                         "test": evaluate(model, features[kind]["test"], test_labels),
                         "training_seconds": timings[name]}
    return {"train_recordings": len(train_rows), "dev_recordings": len(dev_rows),
            "test_recordings": len(test_rows), "train_speakers": list(TRAIN_SPEAKERS),
            "dev_speaker": DEV_SPEAKER, "test_speaker": TEST_SPEAKER,
            "chosen": chosen, "results": results}


def main():
    result = run()
    print("spoken digits · train %d recordings (%s) · dev %s · test %s"
          % (result["train_recordings"], ", ".join(result["train_speakers"]),
             result["dev_speaker"], result["test_speaker"]))
    print("\n%-18s %8s %10s %10s %8s" % ("model", "dev acc", "test acc", "test F1", "train s"))
    for name, row in result["results"].items():
        print("%-18s %8.3f %10.3f %10.3f %8.1f%s" % (name, row["dev_accuracy"],
                                                     row["test"]["accuracy"], row["test"]["macro_f1"],
                                                     row["training_seconds"],
                                                     "  <- chosen" if name == result["chosen"] else ""))
    print("\nper digit (chosen model):")
    for digit, value in result["results"][result["chosen"]]["test"]["per_digit"].items():
        print("  %d  %.3f" % (digit, value))
    pathlib.Path("results.json").write_text(json.dumps(result, indent=2))
    print("\nwrote results.json")


if __name__ == "__main__":
    main()
