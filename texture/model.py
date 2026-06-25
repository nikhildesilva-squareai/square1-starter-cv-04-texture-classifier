"""
Modelling + evaluation. Build a feature matrix from the training tiles, fit an
sklearn classifier (LogisticRegression or RandomForest), and score on val.
Standardise features if you go linear. Tests define the contract for
train_and_evaluate.
"""
from __future__ import annotations

import numpy as np


def train_and_evaluate(
    train_images: list[np.ndarray],
    train_labels: list[str],
    val_images: list[np.ndarray],
    val_labels: list[str],
) -> float:
    """Train on the train split, return VAL ACCURACY as a plain float in [0, 1].

    TODO:
      - turn each image into a feature_vector (features.py)
      - fit a classifier on the TRAIN features only (no val leakage)
      - predict on the val features
      - return accuracy (correct / total) as a float
    """
    raise NotImplementedError("Implement train_and_evaluate")


def confusion(
    train_images: list[np.ndarray],
    train_labels: list[str],
    val_images: list[np.ndarray],
    val_labels: list[str],
    classes: list[str],
) -> np.ndarray:
    """Return the val confusion matrix (rows = true, cols = predicted) as a
    len(classes) x len(classes) int array, ordered by `classes`."""
    raise NotImplementedError("Implement confusion")
