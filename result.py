
import json
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# Load data directly from JSON
with open("out/results.json", "r") as file:
    data = json.load(file)

classes = data["classes"]

# ==========================================
# 1. ACCURACY COMPARISON
# ==========================================

accuracy_names = ["Float", "Fold BN", "PTQ", "QAT", "Golden INT8"]

accuracy_values = [
    data["acc_float"],
    data["acc_fold_bn"],
    data["acc_ptq"],
    data["acc_qat"],
    data["acc_golden_int8"]
]

plt.figure(figsize=(10, 5))
bars = plt.bar(accuracy_names, np.array(accuracy_values) * 100)

plt.title("CNN Accuracy Comparison")
plt.ylabel("Accuracy (%)")
plt.ylim(80, 90)
plt.grid(axis="y", alpha=0.3)

for bar, value in zip(bars, accuracy_values):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.1,
        f"{value * 100:.2f}%",
        ha="center"
    )

plt.tight_layout()
plt.savefig("out/accuracy_comparison.png", dpi=300)
plt.close()

# ==========================================
# 2. CONFUSION MATRIX
# ==========================================

confusion = np.array(data["confusion"])

plt.figure(figsize=(8, 6))
sns.heatmap(
    confusion,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=classes,
    yticklabels=classes
)

plt.title("CNN Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")

plt.tight_layout()
plt.savefig("out/confusion_matrix.png", dpi=300)
plt.close()

# ==========================================
# 3. CLASSIFICATION METRICS
# ==========================================

metrics = data["metrics_test"]

metric_names = ["precision", "recall", "f1"]

metric_values = np.array([
    [metrics[c][m] for c in classes]
    for m in metric_names
]) * 100

x = np.arange(len(classes))
width = 0.25

plt.figure(figsize=(10, 5))

for i, metric in enumerate(metric_names):
    plt.bar(
        x + (i - 1) * width,
        metric_values[i],
        width,
        label=metric.capitalize()
    )

plt.xticks(x, classes)
plt.ylabel("Score (%)")
plt.title("Classification Metrics per Class")
plt.ylim(70, 100)
plt.legend()
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("out/classification_metrics.png", dpi=300)
plt.close()

# ==========================================
# 4. QUANTIZATION AGREEMENT
# ==========================================

agreement = data["agree_golden_qat"] * 100

plt.figure(figsize=(6, 4))
plt.bar(["Golden INT8 vs QAT"], [agreement])

plt.ylim(90, 101)
plt.ylabel("Agreement (%)")
plt.title("Quantization Prediction Agreement")

plt.text(0, agreement + 0.2, f"{agreement:.2f}%", ha="center")

plt.tight_layout()
plt.savefig("out/quantization_agreement.png", dpi=300)
plt.close()

print("Visualization generated successfully!")
