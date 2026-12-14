"""Stage 6d: train and evaluate the drone/bird/balloon classifier."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

FEATURE_NAMES = ["blade_db", "spread", "core", "body_speed"]


def train_and_evaluate(X: np.ndarray, y: np.ndarray, seed: int = 0) -> dict:
    """Train a random forest on 70% of the data and test it on the held-out 30%."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=seed)

    clf = RandomForestClassifier(n_estimators=200, random_state=seed)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    return {
        "model": clf,
        "accuracy": accuracy_score(y_test, y_pred),
        "confusion": confusion_matrix(y_test, y_pred),
        "drone_vs_not": ((y_test == 0) == (y_pred == 0)).mean(),
        "importances": dict(zip(FEATURE_NAMES, clf.feature_importances_)),
    }