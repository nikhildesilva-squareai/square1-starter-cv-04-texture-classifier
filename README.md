# Image Classifier (Custom) — Square 1 AI starter

**Part of [Square 1 AI](https://square1-tutor.vercel.app) · Computer Vision · Project 4.**

✅ **Data included.** The dataset is committed in [`dataset/`](dataset/) and is the **same standardized dataset every learner uses** — so results are comparable. It is 100% synthetic and Square 1-owned (no third-party or personal data). You can also download it as a single file from the project page on Square 1.

🖼️ **Computer vision, no heavy downloads.** The core task runs on the included images with the libraries in `requirements.txt` — no model weights or internet needed. The named deep-learning tool is a **stretch goal** only.

MIT licensed — fork it, build on it, put it in your portfolio.

---

# Image Classifier (Custom) — starter

Starter for Square 1 AI **Computer Vision · Project 4**. Classify texture tiles into four classes from **handcrafted features** — no GPU, no model downloads.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Get the data
The dataset ships in `dataset/` on your project page (Resources → Dataset): `dataset/images/*.png` (400 tiles, 64×64 RGB) and `dataset/labels.csv` (`image, class, split`). Put it beside `train.py` so the paths in `train.py` resolve.

## Your task
Three tests define the contract — they fail until you implement the stubs in `texture/data.py`, `texture/features.py`, and `texture/model.py`:
```bash
pytest -q
python train.py
```
Pipeline: `load_split` → `feature_vector` (orientation-aware features: 2D-FFT energy split, edge/gradient orientation, projection profiles) → `train_and_evaluate` (val accuracy) → `confusion` (4-class matrix). Fit only on the `train` split — never on `val`. Aim for **high val accuracy**, then write up the confusion matrix, the gap vs a naïve flattened-pixel baseline, and which two classes are hardest to tell apart.

Full brief, rubric, and references are on your Square 1 project page. MIT licensed.
