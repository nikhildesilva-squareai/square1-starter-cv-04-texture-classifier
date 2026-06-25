"""Contract tests — fail against the starter stubs; make them pass.

Imports only numpy + Pillow (+ stdlib) and uses tiny in-test images, so they
run anywhere and never touch the real dataset.
"""
import numpy as np
from PIL import Image

from texture import load_split, feature_vector, train_and_evaluate


def _tile(kind: str, n: int = 16) -> np.ndarray:
    """A tiny, clearly-separable texture tile (no dirt) for the contract tests."""
    a = np.zeros((n, n, 3), dtype=np.uint8)
    if kind == "horizontal_stripes":
        a[::2, :, :] = 255           # bright every other ROW
    else:  # "vertical_stripes"
        a[:, ::2, :] = 255           # bright every other COLUMN
    return a


def test_load_split(tmp_path):
    """load_split reads labels.csv, honours the split, returns aligned images+labels."""
    (tmp_path / "images").mkdir()
    Image.fromarray(_tile("horizontal_stripes"), "RGB").save(tmp_path / "images" / "a.png")
    Image.fromarray(_tile("vertical_stripes"), "RGB").save(tmp_path / "images" / "b.png")
    (tmp_path / "labels.csv").write_text(
        "image,class,split\n"
        "a.png,horizontal_stripes,train\n"
        "b.png,vertical_stripes,val\n"
    )
    images, labels = load_split(str(tmp_path), "train")
    assert len(images) == 1 and len(labels) == 1
    assert labels[0] == "horizontal_stripes"
    assert isinstance(images[0], np.ndarray) and images[0].ndim == 3


def test_feature_vector_shape():
    """feature_vector returns a 1-D float vector of the same length for any tile."""
    v1 = feature_vector(_tile("horizontal_stripes"))
    v2 = feature_vector(_tile("vertical_stripes"))
    v1 = np.asarray(v1)
    assert v1.ndim == 1 and v1.shape[0] >= 1
    assert np.asarray(v2).shape == v1.shape          # fixed length across tiles
    assert np.issubdtype(v1.dtype, np.floating)


def test_train_returns_accuracy_float():
    """train_and_evaluate returns a plain float accuracy in [0, 1]."""
    train_imgs = [_tile("horizontal_stripes"), _tile("vertical_stripes")] * 4
    train_lbls = ["horizontal_stripes", "vertical_stripes"] * 4
    val_imgs = [_tile("horizontal_stripes"), _tile("vertical_stripes")]
    val_lbls = ["horizontal_stripes", "vertical_stripes"]
    acc = train_and_evaluate(train_imgs, train_lbls, val_imgs, val_lbls)
    assert isinstance(acc, float)
    assert 0.0 <= acc <= 1.0
