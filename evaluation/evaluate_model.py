
import os
import json

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from datasets import load_dataset
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
from tensorflow.keras.applications.resnet50 import preprocess_input

from PIL import Image
# ==========================================
# CONFIGURATION
# ==========================================

MODEL_PATH = "models/terravision_resnet50.keras"
OUTPUT_DIR = "evaluation/results"

BATCH_SIZE = 32
IMAGE_SIZE = 224

CLASS_NAMES = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake"
]

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==========================================
# LOAD MODEL
# ==========================================

print("\nLoading TerraVision ResNet50 model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully!")


# ==========================================
# LOAD ORIGINAL TEST DATASET
# ==========================================

print("\nLoading original EuroSAT test dataset...")

dataset = load_dataset("giswqs/EuroSAT_RGB")

test_data = dataset["test"]

print("Test images:", len(test_data))


# ==========================================
# IMAGE PREPROCESSING
# ==========================================

def preprocess_image(image):
    image = image.convert("RGB")

    image = image.resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.BILINEAR
    )

    image = np.asarray(image, dtype=np.float32)

    return image


# ==========================================
# BATCH PREDICTION
# ==========================================

y_true = []
y_pred = []
all_probabilities = []

print("\nStarting evaluation...\n")

for start in range(0, len(test_data), BATCH_SIZE):

    end = min(
        start + BATCH_SIZE,
        len(test_data)
    )

    batch = test_data[start:end]

    images = [
        preprocess_image(image)
        for image in batch["image"]
    ]

    X = np.asarray(
        images,
        dtype=np.float32
    )

    X = preprocess_input(X)

    probabilities = model.predict(
        X,
        verbose=0
    )

    predictions = np.argmax(
        probabilities,
        axis=1
    )

    y_true.extend(batch["label"])
    y_pred.extend(predictions)

    all_probabilities.extend(probabilities)

    print(
        f"Processed {end}/{len(test_data)} images"
    )


y_true = np.asarray(y_true)
y_pred = np.asarray(y_pred)
all_probabilities = np.asarray(all_probabilities)


# ==========================================
# EVALUATION METRICS
# ==========================================

accuracy = accuracy_score(
    y_true,
    y_pred
)

precision = precision_score(
    y_true,
    y_pred,
    average="macro",
    zero_division=0
)

recall = recall_score(
    y_true,
    y_pred,
    average="macro",
    zero_division=0
)

f1 = f1_score(
    y_true,
    y_pred,
    average="macro",
    zero_division=0
)

metrics = {
    "test_images": len(y_true),
    "accuracy": float(accuracy),
    "macro_precision": float(precision),
    "macro_recall": float(recall),
    "macro_f1_score": float(f1)
}

print("\n========== TERRAVISION RESULTS ==========")

for key, value in metrics.items():

    if isinstance(value, float):
        print(f"{key}: {value * 100:.2f}%")
    else:
        print(f"{key}: {value}")


# ==========================================
# CLASSIFICATION REPORT
# ==========================================

report = classification_report(
    y_true,
    y_pred,
    target_names=CLASS_NAMES,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()

report_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "classification_report.csv"
    )
)


# ==========================================
# CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_true,
    y_pred
)

plt.figure(figsize=(12, 10))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="YlGnBu",
    xticklabels=CLASS_NAMES,
    yticklabels=CLASS_NAMES
)

plt.title(
    "TerraVision - EuroSAT Test Confusion Matrix"
)

plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")

plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "confusion_matrix.png"
    ),
    dpi=300
)

plt.close()


# ==========================================
# SAVE METRICS
# ==========================================

with open(
    os.path.join(OUTPUT_DIR, "metrics.json"),
    "w"
) as file:

    json.dump(
        metrics,
        file,
        indent=4
    )


# ==========================================
# SAVE IMAGE-WISE PREDICTIONS
# ==========================================

results_df = pd.DataFrame({

    "Filename": test_data["filename"],

    "Actual_Class": [
        CLASS_NAMES[i] for i in y_true
    ],

    "Predicted_Class": [
        CLASS_NAMES[i] for i in y_pred
    ],

    "Confidence": np.max(
        all_probabilities,
        axis=1
    ),

    "Correct": y_true == y_pred

})

results_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "evaluation_results.csv"
    ),
    index=False
)


# ==========================================
# FINAL SUMMARY
# ==========================================

print("\nEvaluation completed successfully!")

print("\nResults saved in:", OUTPUT_DIR)

print("\nGenerated files:")

for filename in os.listdir(OUTPUT_DIR):
    print("-", filename)
