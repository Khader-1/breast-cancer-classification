# Breast Cancer Detection: Binary Classification

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Khader-1/breast-cancer-classification/blob/main/breast_cancer_classification.ipynb)

Machine Learning course project (IUG). Logistic regression and an artificial neural network,
both in PyTorch, classify tumours in the Breast Cancer Wisconsin (Diagnostic) dataset as
malignant or benign. Stage 1 trains on the original data; Stage 2 rebalances the training set
with SMOTE and trains again.

## Files

- `breast_cancer_classification.ipynb`: the full project, with outputs.
- `requirements.txt`: package versions used.

The notebook covers Stage 1 (original data) and Stage 2 (SMOTE on the training set only),
plus early stopping, a decision threshold chosen on the validation set, repeated
stratified cross-validation, and a weighted loss compared with SMOTE.

## Run in Colab

Click the badge above, then **Runtime > Run all**. Colab already has PyTorch and
scikit-learn. If `imblearn` is missing, run `!pip install imbalanced-learn` first.

## Run locally

Python 3.12 is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

```bash
jupyter notebook breast_cancer_classification.ipynb
```

Then choose **Run All**. The dataset ships with scikit-learn, so nothing needs to be
downloaded. A full run takes about one to two minutes on a laptop CPU. All random seeds are fixed (42),
so results are reproducible.
