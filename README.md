# Flower Classifier (Week 3)

This notebook builds, evaluates, and inspects an Iris species classifier using a stratified train/test split, a majority-class baseline, and a leakage-free scikit-learn pipeline.

## Workflow Overview
1. Load the Iris dataset and separate input features (cm) from the species target.
2. Split 80/20 with stratification (`random_state=42`) to keep class counts balanced.
3. Fit a `DummyClassifier` (`most_frequent`) baseline on training data only.
4. Fit a `Pipeline` with `StandardScaler` and `LogisticRegression` (`max_iter=1000`, `random_state=42`) on training data only.
5. Compare accuracy, macro F1, per-class precision/recall/F1, and confusion matrices on the 30-row test set.
6. Inspect misclassified rows (`77` and `134`) and compare against training averages.
7. Document limitations and run one hypothetical demo prediction with a clear non-verification notice.

## Libraries Used and What Each One Does
- `numpy`: Handles numeric arrays and fast array-level checks across predictions and masks.
- `pandas`: Stores the feature matrix, target series, comparison tables, confusion matrices, and the single-row demo input with column names intact.
- `scikit-learn` (`sklearn`):
  - `datasets.load_iris`: Loads the original 150-row Iris dataset with feature names and target labels.
  - `model_selection.train_test_split`: Creates the reproducible 80/20 stratified split so every species stays balanced.
  - `dummy.DummyClassifier`: Builds the simple baseline floor that predicts the most frequent training class.
  - `preprocessing.StandardScaler`: Centers and scales each measurement feature so Logistic Regression is not dominated by raw unit scale.
  - `linear_model.LogisticRegression`: Learns linear decision boundaries across the three flower classes and outputs class probabilities.
  - `pipeline.Pipeline`: Keeps scaling and classification chained together so test data never leaks into preprocessing.
  - `metrics` (`accuracy_score`, `precision_score`, `recall_score`, `f1_score`, `confusion_matrix`): Computes overall and per-class evaluation scores plus labeled error matrices.
- `warnings`: Captures convergence warnings during fitting so silent solver issues do not slip past.
- `IPython.display` (`Markdown`, `display`): Renders the styled demo notice directly in the notebook output.

## Setup and Run
```bash
pip install -r requirements.txt