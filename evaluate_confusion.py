import os, io, json, pathlib, itertools, time
from pathlib import Path
from typing import List, Tuple
import requests
from PIL import Image
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt

from dotenv import load_dotenv

# Load .env
load_dotenv()

# -----------------------------
# CONFIG
# -----------------------------
# Test directory: subfolders are class names
TEST_DIR = "dataset/test"  # <- change to your path

# Prediction mode: 'azure' or 'fastapi'
PREDICT_MODE = "azure"  # or "fastapi"

# If using Azure Custom Vision directly:
AZURE_PREDICTION_KEY = os.getenv("AZURE_PREDICTION_KEY")
AZURE_PROJECT_ID = os.getenv("AZURE_PROJECT_ID")
AZURE_ITERATION_NAME = os.getenv("AZURE_ITERATION_NAME", "Iteration1")
# Example endpoint format:
#   https://<your-region>.api.cognitive.microsoft.com/customvision/v3.0/Prediction/{projectId}/classify/iterations/{publishedName}/image
AZURE_PREDICT_URL = os.getenv("AZURE_PREDICTION_URL")

# If using your FastAPI service:
#   assumes POST /predict with form-data file field named "file"
FASTAPI_URL = "http://127.0.0.1:8000/predict"

TOPK = 3  # also compute Top-K accuracy

# -----------------------------
# Utilities
# -----------------------------
def iter_images(root: str) -> List[Tuple[str, str]]:
    """Yield (image_path, true_label) from class-subfolder structure."""
    rootp = Path(root)
    for cls_dir in sorted(d for d in rootp.iterdir() if d.is_dir()):
        label = cls_dir.name
        for img in cls_dir.rglob("*"):
            if img.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                yield str(img), label

def load_image_bytes(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()

def predict_azure(image_bytes: bytes) -> List[Tuple[str, float]]:
    """Return list of (label, prob) from Azure Custom Vision."""
    url = AZURE_PREDICT_URL or f"https://example.com/customvision/v3.0/Prediction/{AZURE_PROJECT_ID}/classify/iterations/{AZURE_ITERATION_NAME}/image"
    headers = {
        "Prediction-Key": AZURE_PREDICTION_KEY,
        "Content-Type": "application/octet-stream",
    }
    r = requests.post(url, headers=headers, data=image_bytes, timeout=30)
    r.raise_for_status()
    data = r.json()
    # Expected: {"predictions":[{"probability":0.99,"tagId":"...","tagName":"apple"}, ...]}
    preds = data.get("predictions", [])
    return [(p["tagName"], float(p["probability"])) for p in preds]

def predict_fastapi(image_bytes: bytes) -> List[Tuple[str, float]]:
    """Return list of (label, prob) calling your /predict."""
    files = {"file": ("image.jpg", image_bytes, "application/octet-stream")}
    r = requests.post(FASTAPI_URL, files=files, timeout=30)
    r.raise_for_status()
    data = r.json()
    # Expect your API to return something like:
    # {"dish":"apple","confidence":0.97, ...}
    dish = data.get("dish")
    conf = float(data.get("confidence") or 0.0)
    if dish:
        return [(dish, conf)]
    return []

def get_predictions(image_bytes: bytes) -> List[Tuple[str, float]]:
    if PREDICT_MODE == "azure":
        return predict_azure(image_bytes)
    else:
        return predict_fastapi(image_bytes)

# -----------------------------
# Evaluation
# -----------------------------
def main():
    items = list(iter_images(TEST_DIR))
    if not items:
        print(f"No images found under: {TEST_DIR}")
        return

    # Build label set from folders
    classes = sorted({label for _, label in items})
    class_to_idx = {c: i for i, c in enumerate(classes)}

    y_true_idx = []
    y_pred_idx = []
    topk_hits = 0
    top1_hits = 0

    for path, true_label in items:
        try:
            img_bytes = load_image_bytes(path)
            preds = get_predictions(img_bytes)  # list of (label, prob)
            preds_sorted = sorted(preds, key=lambda x: x[1], reverse=True)
            if preds_sorted:
                top1_label = preds_sorted[0][0]
                topk_labels = [l for l, _ in preds_sorted[:TOPK]]
            else:
                top1_label = None
                topk_labels = []

            y_true_idx.append(class_to_idx[true_label])

            if top1_label in class_to_idx:
                y_pred_idx.append(class_to_idx[top1_label])
            else:
                # unseen label → treat as incorrect prediction
                y_pred_idx.append(-1)  # mark; we'll map to 'Unknown'
            # Accuracy metrics
            if top1_label == true_label:
                top1_hits += 1
            if true_label in topk_labels:
                topk_hits += 1
        except Exception as e:
            print(f"[WARN] Failed on {path}: {e}")
            # Count as unknown prediction
            y_true_idx.append(class_to_idx[true_label])
            y_pred_idx.append(-1)

    # Map unknown pred (-1) into an extra "Unknown" class for the confusion matrix
    classes_extended = classes + ["Unknown"]
    y_pred_idx = [p if p >= 0 else len(classes) for p in y_pred_idx]

    cm = confusion_matrix(y_true_idx, y_pred_idx, labels=list(range(len(classes_extended))))
    # Normalize by true class
    cm_norm = cm.astype("float") / (cm.sum(axis=1, keepdims=True) + 1e-12)

    # Report
    top1_acc = top1_hits / len(items)
    topk_acc = topk_hits / len(items)
    print(f"\nSamples: {len(items)}")
    print(f"Top-1 Accuracy: {top1_acc:.4f}")
    print(f"Top-{TOPK} Accuracy: {topk_acc:.4f}")

    # Classification report (excluding 'Unknown' to avoid skew)
    valid_labels = list(range(len(classes)))
    print("\nClassification Report (Top-1):")
    try:
        print(classification_report(y_true_idx, [p if p < len(classes) else -1 for p in y_pred_idx],
                                    labels=valid_labels,
                                    target_names=classes,
                                    zero_division=0))
    except Exception as e:
        print(f"[INFO] Could not compute classification_report cleanly: {e}")

    # Save confusion matrix images
    out_dir = Path("eval_out")
    out_dir.mkdir(parents=True, exist_ok=True)

    def plot_cm(matrix, title, fname):
        fig = plt.figure(figsize=(max(6, len(classes_extended)*0.5), max(5, len(classes_extended)*0.5)))
        plt.imshow(matrix, interpolation="nearest")
        plt.title(title)
        plt.colorbar()
        tick_marks = np.arange(len(classes_extended))
        plt.xticks(tick_marks, classes_extended, rotation=45, ha="right")
        plt.yticks(tick_marks, classes_extended)
        plt.ylabel("True label")
        plt.xlabel("Predicted label")
        plt.tight_layout()
        fig.savefig(out_dir / fname, dpi=200, bbox_inches="tight")
        plt.close(fig)

    plot_cm(cm, "Confusion Matrix (counts)", "confusion_counts.png")
    plot_cm(cm_norm, "Confusion Matrix (row-normalized)", "confusion_normalized.png")

    # Also save raw matrices
    np.savetxt(out_dir / "confusion_counts.csv", cm, fmt="%d", delimiter=",")
    np.savetxt(out_dir / "confusion_normalized.csv", cm_norm, fmt="%.6f", delimiter=",")

    print(f"\nSaved to: {out_dir.resolve()}")
    print(" - confusion_counts.png")
    print(" - confusion_normalized.png")
    print(" - confusion_counts.csv")
    print(" - confusion_normalized.csv")

if __name__ == "__main__":
    main()
