"""
Feature engineering — the heart of this project. Turn one RGB tile into a small
FIXED-LENGTH feature vector that captures the texture's *structure*, so a classic
classifier can separate the four classes despite colour jitter, rotation, and
noise. Raw flattened pixels will NOT cut it.

Ideas (you choose): 2D-FFT energy split into horizontal vs vertical bands,
edge / gradient-orientation balance, row vs column projection profiles. numpy +
Pillow are enough; scikit-image is allowed if you prefer.

Tests define the contract: feature_vector must return a 1-D float vector of the
SAME length for any tile.
"""
from __future__ import annotations

import numpy as np

# The contract length your feature_vector must always return. Pick whatever
# length your feature set needs, then set it here so the rest of the code agrees.
FEATURE_LENGTH = 8


def feature_vector(image: np.ndarray) -> np.ndarray:
    """Map one HxWx3 uint8 RGB tile to a 1-D float feature vector.

    TODO:
      - convert to grayscale (e.g. Pillow .convert("L") or a luminance combo)
      - compute orientation-aware features (FFT energy by orientation, edge /
        gradient orientation, projection-profile variance, ...)
      - return a numpy float array of length FEATURE_LENGTH (same for every tile)
    """
    raise NotImplementedError("Implement feature_vector")
