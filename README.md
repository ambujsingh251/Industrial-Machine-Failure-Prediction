# Industrial Machine Failure Prediction for Predictive Maintenance

**Course:** Applied Predictive Analysis  
**Programme:** B.Tech (CSE - AI & ML)  
**Dataset:** UCI AI4I 2020 Predictive Maintenance Dataset

## Project overview

This project uses machine-learning methods to identify machine-failure records from operating sensor readings. It explores the AI4I 2020 dataset, prepares sensor features, compares four classification models, evaluates a Random Forest maintenance-alert threshold, and includes regression experiments for tool wear and torque.

The project is a record-level failure-risk classification exercise. It does not estimate how long before a failure an alert would occur.

## Dataset

- Source: UCI AI4I 2020 Predictive Maintenance Dataset.
- 10,000 rows and 14 columns.
- Target column: `Machine failure` (0 = no failure, 1 = failure).
- Failure records: 339 (3.39%).
- No-failure records: 9,661.
- Missing values: 0; duplicate rows: 0.

The notebook excludes identifier columns and failure-type labels from model inputs to avoid target leakage. Machine `Type` is one-hot encoded and numerical sensor features are standardized. The data is split using a stratified 80:20 train/test split.

## Methodology

1. Load and inspect the AI4I dataset.
2. Explore machine sensor readings and failure distribution.
3. Prepare model inputs and engineer sensor-based features, including temperature difference, estimated power, and torque multiplied by tool wear.
4. Train and compare Logistic Regression, Decision Tree, Random Forest, and Support Vector Machine (SVM).
5. Address class imbalance using class weighting where supported.
6. Evaluate a Random Forest maintenance-alert threshold of 0.30, selected using validation data.
7. Perform 5-fold stratified cross-validation.
8. Run regression experiments for tool wear and torque.

**Tools:** Python, pandas, NumPy, scikit-learn, and Matplotlib.

## Results reported in the presentation

Random Forest at probability threshold 0.30 on the held-out test set:

| Metric | Result |
|---|---:|
| ROC-AUC | 97.2% |
| Precision | 93.3% |
| Recall | 82.4% |
| F1-score | 87.5% |

Confusion-matrix counts at threshold 0.30:

| Outcome | Count |
|---|---:|
| True negatives (TN) | 1,928 |
| False positives (FP) | 4 |
| False negatives (FN) | 12 |
| True positives (TP) | 56 |

Five-fold stratified cross-validation at threshold 0.30:

| Metric | Mean ± standard deviation |
|---|---:|
| F1-score | 0.860 ± 0.038 |
| PR-AUC | 0.897 ± 0.042 |

The presentation reports Random Forest as having the highest default-threshold F1-score among the four compared classification models. The notebook also shows the model comparison and detailed evaluation.

## Regression experiments

- Tool-wear regression: R² = 0.099.
- Torque regression: R² = 0.824.

Tool-wear regression performance was weak in this experiment. These regression results are separate from the machine-failure classification task.

## Run the notebook in Google Colab

1. Download `Industrial_Machine_Failure_Prediction.ipynb` and `ai4i2020.csv`.
2. Open [Google Colab](https://colab.research.google.com/).
3. Choose **File → Upload notebook** and upload the `.ipynb` file.
4. Run the notebook cells from top to bottom.
5. When the upload prompt appears, select `ai4i2020.csv`.
6. Continue running the cells to view dataset exploration, model comparison, threshold evaluation, confusion-matrix results, regression experiments, and demonstration examples.

The notebook installs the required Python packages in the Colab runtime. Internet access may be required for package installation.

## Limitations

- The AI4I 2020 dataset is synthetic and does not represent live factory deployment data.
- Failure records are relatively rare compared with no-failure records.
- The model predicts the failure label for an individual record; it does not measure early-warning lead time or time-to-failure.
- The results should be treated as an academic benchmark and decision-support demonstration, not proof of performance on real industrial machines.
- Real deployment would require validation using timestamped, machine-specific industrial data.

## References

- Matzka, S. (2020). *Explainable Artificial Intelligence for Predictive Maintenance Applications.* DOI: [10.1109/AI4I49448.2020.00023](https://doi.org/10.1109/AI4I49448.2020.00023).
- UCI Machine Learning Repository: [AI4I 2020 Predictive Maintenance Dataset](https://doi.org/10.24432/C5HS5C).
