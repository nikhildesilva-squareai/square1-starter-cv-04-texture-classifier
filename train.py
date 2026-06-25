"""
End-to-end training run:  python train.py
Loads the splits, trains on handcrafted features, prints val accuracy + the
confusion matrix over the four texture classes.
"""
from texture import load_split, train_and_evaluate, confusion

CLASSES = ["horizontal_stripes", "vertical_stripes", "polka_dots", "checkerboard"]


def main() -> None:
    train_images, train_labels = load_split("dataset", "train")
    val_images, val_labels = load_split("dataset", "val")

    acc = train_and_evaluate(train_images, train_labels, val_images, val_labels)
    print(f"Val accuracy: {acc:.3f}  (chance = {1 / len(CLASSES):.2f})")

    cm = confusion(train_images, train_labels, val_images, val_labels, CLASSES)
    print("\nConfusion matrix (rows = true, cols = predicted):")
    print("classes:", CLASSES)
    print(cm)


if __name__ == "__main__":
    main()
