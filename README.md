# ml-learn

Classic machine learning algorithms implemented from scratch in Python and NumPy: no scikit-learn, no PyTorch. I wrote these to understand how each method works, including deriving the gradients by hand (the derivations are in the code comments). Thank you to [StatQuest](https://www.youtube.com/c/joshstarmer) for teaching me all of these algorithms.

## Highlights

| Project | What it does | Result |
|---|---|---|
| **Neural network** (`neuralnet.py`) | 784-128-64-10 fully connected network for MNIST digit classification, with hand-written forward pass, softmax + cross-entropy loss, and backpropagation, trained with mini-batch gradient descent | **97.46%** test accuracy (lr 0.025, 50 epochs, batch size 100) |
| **Random forest** (`randomforest.py`) | Bootstrap sampling, random feature subsets at each split, majority vote, and out-of-bag accuracy estimation. Built on my own decision tree | Kaggle Titanic: **0.79186** (2000 trees, 4 features per split, max tree depth of 6) |
| **Decision tree** (`decisiontree.py`) | Binary classification tree using Gini impurity. Finds the best threshold per feature with a single sorted sweep, with max-depth and minimum-size stopping rules | Depth tuned on a held-out split |

## All algorithms (`ml-algos-scratch/`)

| File | Algorithm | Dataset |
|---|---|---|
| `linearreg.py` | Linear regression with gradient descent, with a live plot of the fitted line | Synthetic data |
| `multiplereg.py` | Multiple linear regression with feature standardization, written as a reusable class (the original pre-refactor version is kept in comments for reference) | Student Performance |
| `logisticreg.py` | Logistic regression with binary cross-entropy loss | Heart disease risk |
| `knearest.py` | k-nearest neighbors with standardized features and majority vote | Iris |
| `decisiontree.py` | Decision tree (Gini impurity) | Titanic |
| `randomforest.py` | Random forest with out-of-bag evaluation | Titanic |
| `neuralnet.py` | 3-layer neural network with backpropagation | MNIST |

## Titanic pipeline

- Encoded sex as a binary feature.
- Filled in missing ages by predicting them with my own multiple regression model (from `multiplereg.py`), trained on passengers with known ages using class, sex, siblings/spouses, parents/children and fare.
- Features: class, sex, age, siblings/spouses, parents/children, fare.
- Tuned tree depth on a validation split, then trained the final forest of 2,000 trees (depth 6, 4 random features per split) on the full training set.

## Datasets

All datasets are in `datasets/`:

- **MNIST:** the four `.idx` files, in `datasets/mnist/`
- **Titanic:** from Kaggle's "Titanic - Machine Learning from Disaster" (`Titanic-Train-Dataset.csv`, `Titanic-Test-Dataset.csv`)
- **Iris:** `Iris.csv`
- **Student Performance:** `Student_Performance.csv`
- **Heart disease risk:** `heart_disease_risk_dataset_earlymed.csv`

## Running

```
pip install numpy pandas matplotlib
python ml-algos-scratch/neuralnet.py
```

Run the scripts from the repo root, since the data paths are relative to it.

## Also

Worked through the [numpy-100 exercises](https://github.com/rougier/numpy-100) to practice NumPy.