"""Generate (or load) the dataset, train the classifier, print the results.

Run from the project root:  uv run python scripts/train_classifier.py
"""
import os
import numpy as np

from radar_sim.config import RadarConfig
from radar_sim.dataset import make_dataset, CLASSES
from radar_sim.classifier import train_and_evaluate

PATH = "output/dataset.npz"

if os.path.exists(PATH):
    data = np.load(PATH)
    X, y = data["X"], data["y"]
    print(f"Loaded {len(y)} examples from {PATH}")
else:
    print("Generating dataset (about 2 minutes)...")
    X, y = make_dataset(100, RadarConfig())
    os.makedirs("output", exist_ok=True)
    np.savez(PATH, X=X, y=y)

results = train_and_evaluate(X, y)
print(f"Accuracy:           {results['accuracy']:.1%}")
print(f"Drone vs not-drone: {results['drone_vs_not']:.1%}")
print("Confusion matrix (rows = true, columns = predicted):", CLASSES)
print(results["confusion"])
print("Feature importances:")
for name, imp in results["importances"].items():
    print(f"  {name:11s} {imp:.2f}")