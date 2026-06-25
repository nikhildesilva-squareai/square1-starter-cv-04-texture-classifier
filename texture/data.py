"""
Data loading. Read labels.csv and open the PNG tiles with Pillow. Respect the
`split` column — never train on, or fit anything on, the val rows. Tests define
the contract.
"""
from __future__ import annotations

import numpy as np


def load_split(dataset_dir: str, split: str) -> tuple[list[np.ndarray], list[str]]:
    """Load all images for one split.

    TODO:
      - read `<dataset_dir>/labels.csv` (columns: image, class, split)
      - keep only rows where the `split` column == `split` ("train" or "val")
      - open each `<dataset_dir>/images/<image>` with Pillow as RGB
      - return (images, labels) where:
          images = list of HxWx3 uint8 numpy arrays
          labels = list of class strings, aligned with `images`
    """
    raise NotImplementedError("Implement load_split")
