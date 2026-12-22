Parkinson's Disease Detection System
A machine-learning and deep-learning project that analyzes biomedical
voice measurements to classify whether a record is associated with
Parkinson's disease. The project compares classical machine-learning
models, an Artificial Neural Network (ANN), and two hybrid ensemble
approaches.
Important: This project is an educational/research prototype. It
is not a medical device and must not be used to diagnose Parkinson's
disease or make treatment decisions.

Features
- Loads the parkinsons.data dataset.
- Preprocesses the data while keeping the test set separate from
  training-only transformations.
- Handles class imbalance with SMOTE when the training-set
  minority-class ratio is below the configured threshold.
- Selects the 15 highest-scoring features using ANOVA F-tests.
- Trains and tunes four classical ML models:
  - Support Vector Machine (SVM)
  - Random Forest
  - XGBoost
  - Logistic Regression
- Trains a fully connected Artificial Neural Network (ANN).
- Evaluates two hybrid approaches:
  - Soft-voting ensemble
  - Out-of-fold (OOF) stacking with Logistic Regression as the
    meta-model
- Reports Accuracy, Precision, Recall, F1-score, and ROC-AUC.
- Saves model-comparison data and evaluation plots.
Tech Stack
- Language: Python
- Data handling: NumPy, Pandas
- Visualization: Matplotlib, Seaborn
- Machine learning: Scikit-learn, XGBoost, imbalanced-learn
- Deep learning: TensorFlow / Keras
Project Structure
Keep the Python script and dataset in the same directory:
parkinsons-detection/
├── main.py
├── parkinsons.data
└── README.md
main.py is a suggested filename for the supplied script. If your
script has a different name, use that filename in the run command below.
Dataset
The script expects a file named parkinsons.data in the project
directory.

The code uses: - status as the target column. - name as an
identifier column, which is removed before training. - The remaining
columns as input features.

The dataset is not included in this repository by this README. Obtain
the dataset from a source you are permitted to use and place
parkinsons.data beside the Python script.
Installation
1. Create and activate a virtual environment (recommended)
Windows PowerShell:
python -m venv venv
.\venv\Scripts\Activate.ps1
macOS / Linux:
python3 -m venv venv
source venv/bin/activate
2. Install dependencies
python -m pip install --upgrade pip
pip install numpy pandas matplotlib seaborn scikit-learn xgboost imbalanced-learn tensorflow
If TensorFlow installation fails, check that your Python version and
operating system are supported by the TensorFlow release you are
installing.
Run the Project
From the project directory, run:
python main.py
The script trains the models, evaluates them, prints the comparison
table, and saves the output files in the current working directory.

The first run may take some time because GridSearchCV tests multiple
hyperparameter combinations and the stacking stage trains models across
folds.
Workflow
1. Load data: Read parkinsons.data into a Pandas DataFrame.
2. Prepare features and target: Drop the name identifier (if
   present), then separate status from the input features.
3. Split data: Create a stratified 80/20 train-test split.
4. Scale features: Fit StandardScaler on the training data and
   transform the test data.
5. Balance training data: Apply SMOTE to the training data only
   when the configured imbalance threshold is met.
6. Select features: Use SelectKBest with f_classif to retain 15
   features.
7. Train classical models: Tune SVM, Random Forest, XGBoost, and
   Logistic Regression using grid search with cross-validation.
8. Train ANN: Train a dense neural network with batch
   normalization, dropout, L2 regularization, early stopping, and
   learning-rate reduction.
9. Build ensembles: Average base-model probabilities for soft
   voting and generate out-of-fold predictions for stacking.
10. Evaluate and export: Calculate metrics, plot comparisons, and
    export the results.
Models
  Model                               Approach
  SVM                                 RBF, polynomial, and sigmoid
kernels are considered during
tuning

  Random Forest                       Tuned ensemble of decision trees

  XGBoost                             Tuned gradient-boosted trees

  Logistic Regression                 Tuned linear classification model

  ANN                                 Dense neural network with ReLU
hidden layers and sigmoid output

  Soft Voting                         Average of predicted probabilities
from the five base models
OOF Stacking                        Uses out-of-fold base-model
predictions to train a Logistic
Regression meta-model
Evaluation Metrics
- Accuracy: Fraction of predictions that are correct.
- Precision: Fraction of predicted positive cases that are truly
  positive.
- Recall: Fraction of actual positive cases correctly identified.
- F1-score: Harmonic mean of precision and recall.
- ROC-AUC: Measures how well the model separates the two classes
  across classification thresholds.
For a health-related classification task, accuracy alone is not
sufficient. Review recall, precision, F1-score, ROC-AUC, and the
confusion matrix together.
Output Files
After a successful run, the script is designed to generate:

  File                         Description
  model_comparison.csv       Evaluation metrics for all trained models
accuracy_comparison.png    Accuracy comparison bar chart
f1_comparison.png          F1-score comparison bar chart
confusion_matrix.png       Confusion matrix for the OOF stacking model
roc_curve_comparison.png   ROC curves for the evaluated models

When run in Google Colab, the script also attempts to download these
files automatically.
Run in Google Colab
1. Upload the Python script and parkinsons.data to the Colab session.
2. Install the dependencies in a notebook cell:
   !pip install xgboost imbalanced-learn
   Install any other missing libraries if the runtime does not already
   include them.
3. Run the script, or copy its sections into notebook cells in order.
4. Download the generated CSV and plot files from the Colab session.
Notes and Limitations
- The code uses a stratified train-test split and fits the scaler and
  feature selector using training data, rather than fitting them on
  the test set.
- SMOTE is applied only to the training split. However, feature
  selection and resampling are performed before the grid-search
  cross-validation. For a stricter validation design, put
  preprocessing, resampling, and feature selection inside an
  imbalanced-learn pipeline so each cross-validation fold learns them
  only from its own training fold.
- The script uses accuracy as the GridSearchCV scoring metric. For an
  imbalanced medical dataset, consider comparing models with metrics
  such as recall, F1, or ROC-AUC as well.
- The ANN probability output has shape (n_samples, 1). Check that it
  is flattened before passing it to ROC-AUC calculation; the current
  metric helper's handling of one-column probability arrays may need
  adjustment.
- The script imports Streamlit but does not currently implement a
  Streamlit interface.
- The script trains and evaluates models but does not save trained
  model files or provide a separate prediction API.
Future Improvements
- Use an imblearn pipeline to prevent cross-validation leakage
  during resampling and feature selection.
- Add repeated stratified cross-validation and confidence intervals.
- Tune the classification threshold based on the intended evaluation
  objective.
- Add explainability methods such as permutation importance or SHAP.
- Save the fitted preprocessing objects and trained models for
  reproducible inference.
- Build a Streamlit interface for interactive predictions, if desired.
- Validate the system on independent data before making any real-world
  claims.
Disclaimer
This project is intended for learning and experimentation with
machine-learning techniques. Predictions are not a clinical diagnosis.
Any real-world clinical use would require appropriate clinical
validation, regulatory review, and oversight by qualified healthcare
professionals.