# eHCAN – Fake News Detection (Student 2: Model)

Hierarchical attention network with CNN and stylistic features (eHCAN), trained on the
cleaned **WELFake V2** data prepared by Student 1. This repository contains the model,
trained weights, the inference function used by the web application (Student 3), and the
experimental results.

```
Student 1 (data)  ──►  Student 2 (eHCAN model, this repo)  ──►  Student 3 (web app)
```

## Repository layout

| Path | Content |
|---|---|
| `ehcan/model.py` | eHCAN architecture (PyTorch) |
| `ehcan/preprocessing*.py`, `feature_extraction.py`, `build_inputs_v2.py` | Student 1 preprocessing, reused unchanged so inference = training |
| `artifacts/` | Vocabulary (40k), GloVe-100d embedding matrix, feature scaler, config (Student 1, frozen) |
| `checkpoints/ehcan_final.pt` | Selected final model (weights + hyper-parameters) |
| `checkpoints/ehcan_<config>_s<seed>.pt` | All experiment checkpoints |
| `predict.py` | `FakeNewsPredictor` – inference interface for the web app |
| `notebooks/ehcan_training.ipynb` | Kaggle training notebook (GPU T4) |
| `results/` | `results_val.json`, `results_test.json`, `hist_*.json` (per-epoch), `learning_curves.png`, `attention_examples.txt` |
| `checkpoints/final_choice.json` | Selected config, seed and hyper-parameters |

Training tensors (~520 MB) are **not** in the repo (GitHub limit); they are in Student 1's
delivery (`tensors_final/`).

## Architecture

1. **Word level** – frozen GloVe 100d → Conv1D (128 filters, k=3, ReLU) → BiGRU (64×2) → word attention → sentence vector
2. **Sentence level** – BiGRU (64×2) → sentence attention → article vector
3. **Stylistic branch** – 12 style features (+ VADER) clipped to [-5, 5] → Linear(32) + ReLU, concatenated to the article vector
4. **Output** – dropout → Linear → 1 logit (`BCEWithLogitsLoss`, `pos_weight≈1.30`; sigmoid at inference)

Input: article body, max 48 sentences × 50 words. PAD words and empty sentences are masked
(no NaN on all-masked sequences).

## Training protocol (anti-overfitting)

- Splits from Student 1 are group- and near-duplicate-disjoint (MinHash Jaccard ≥ 0.8); vocabulary and scaler fitted on train only.
- Model selection **only on validation macro-F1**; early stopping (patience 3, max 15 epochs), `ReduceLROnPlateau`.
- Dropout 0.4, AdamW weight decay 1e-4, gradient clipping 5, frozen embeddings.
- Fixed decision threshold 0.5 (not tuned).
- Three matched configurations × 3 seeds (42, 43, 44): `text_only`, `text_style12`, `text_all13`.
- Test split opened **once**, after the final configuration was frozen. FA-KES is used only as an external report (it had already been examined by Student 1, so it is not an untouched benchmark).

## Results

### Validation (5,985 articles, mean ± std over 3 seeds)

| Config | Macro F1 | Accuracy | Balanced acc. | Recall REAL | Recall FAKE | ROC-AUC |
|---|---|---|---|---|---|---|
| Majority class | 0.3549 | 0.5500 | 0.5000 | 1.0000 | 0.0000 | – |
| 13 features + LR (Student 1) | 0.7823 | 0.7876 | – | 0.8581 | 0.7014 | – |
| TF-IDF + LR (Student 1) | 0.9462 | 0.9467 | – | – | – | – |
| **eHCAN text only** | **0.9905 ± 0.0006** | 0.9906 ± 0.0006 | 0.9902 ± 0.0006 | 0.9939 ± 0.0014 | 0.9865 ± 0.0017 | 0.9996 ± 0.0000 |
| eHCAN text + 12 style | 0.9893 ± 0.0017 | 0.9894 ± 0.0017 | 0.9891 ± 0.0017 | 0.9918 ± 0.0037 | 0.9864 ± 0.0037 | 0.9994 ± 0.0002 |
| eHCAN text + 13 features | 0.9902 ± 0.0012 | 0.9903 ± 0.0012 | 0.9901 ± 0.0013 | 0.9919 ± 0.0017 | 0.9882 ± 0.0027 | 0.9996 ± 0.0001 |

The three eHCAN variants are **statistically equivalent** (differences < 1 std). Stylistic
features bring no measurable gain on WELFake once the text encoder is used: the text alone
already reaches ~99 %. The selected model is `text_only`, seed 43 (best validation macro F1,
simplest model).

### Test (6,018 articles, opened once after freezing the model)

| Model | Macro F1 | Accuracy | Balanced acc. | Recall REAL | Recall FAKE | ROC-AUC |
|---|---|---|---|---|---|---|
| eHCAN text only (s43) | **0.9895** | 0.9897 | 0.9891 | 0.9931 | 0.9852 | 0.9995 |

Confusion matrix (rows = true, cols = predicted, REAL/FAKE): `[[3430, 24], [38, 2526]]`.
Test ≈ validation → no sign of selection overfitting.

### Overfitting check

`results/learning_curves.png`: validation loss stays at or below training loss for every run
(dropout active during training), and the best epoch is kept via early stopping. Several runs
were still improving at the 15-epoch cap, so a slightly longer budget could add a small gain.

![learning curves](results/learning_curves.png)

## Usage

```bash
pip install -r requirements.txt
python -c "import nltk; nltk.download('vader_lexicon')"
python predict.py article.txt
```

```python
from predict import FakeNewsPredictor
p = FakeNewsPredictor()          # CPU or GPU, auto-detected
r = p.predict(article_body)      # English body, >= 50 words after cleaning, not the title
r["label"], r["p_fake"]          # "FAKE"/"REAL", probability of FAKE
r["top_sentences"]               # most attended sentences
r["sentences"]                   # per-sentence + per-word attention (for visualisation)
r["features"]                    # raw stylistic features
```

Do not clean or lowercase the text before calling `predict` – the same Student 1 cleaning
pipeline is applied internally.

## Limitations

- Labels are WELFake source-level labels; the model learns dataset patterns, it does **not** verify facts. Attention shows what the model used, not why an article is false.
- Some residual source artefacts exist in the data (e.g. `getty`, `|`, missing apostrophes such as `couldn`, Reuters-style `u.s.` / `inc`), which can act as shortcuts and inflate in-domain scores. `results/attention_examples.txt` confirms it: for FAKE articles the
most attended sentences are often publisher boilerplate such as "watch the segment below :" or
"via : breitbart news", i.e. **source style rather than content**. In-domain ~99 % should
therefore not be read as fact-checking ability; external evaluation (FA-KES) is expected to be much lower.
- English only; articles shorter than 50 words are rejected.

## Credits

Data preparation, cleaning, features and artifacts: Student 1. Model, training and inference: Student 2.
Paper: *Enhancing hierarchical attention networks with CNN and stylistic features for fake news detection*.
