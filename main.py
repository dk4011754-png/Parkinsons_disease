# ==========================================
# PARKINSON DISEASE DETECTION SYSTEM
# ==========================================
# This script contains all steps. You can run it locally in VS Code
# or copy and paste sections into separate Google Colab cells.

# ------------------------------------------
# STEP 1: Install & Import Libraries
# ------------------------------------------
# In Colab, run this first:
# !pip install xgboost streamlit imbalanced-learn

import os
import warnings
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, confusion_matrix, precision_score,
    recall_score, f1_score, roc_auc_score, roc_curve
)
from imblearn.over_sampling import SMOTE

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.regularizers import l2
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

warnings.filterwarnings('ignore')

print("GPU:", tf.config.list_physical_devices('GPU'))
print("Step 1 Complete: Libraries imported.")

# ------------------------------------------
# STEP 2: Load Dataset
# ------------------------------------------
base_dir = os.path.dirname(__file__) if "__file__" in globals() else "."
file_path = os.path.join(base_dir, "parkinsons.data")
df = pd.read_csv(file_path)

print("\n--- Dataset Info ---")
print("First 5 rows:")
print(df.head())
print("\nDataset Shape:", df.shape)

print("\nStep 2 Complete: Dataset loaded.")

# ------------------------------------------
# STEP 3: Proper Preprocessing
# ------------------------------------------
if 'name' in df.columns:
    df = df.drop(columns=['name'])

X = df.drop(columns=['status'])
y = df['status']

# 1. SPLIT FIRST to prevent leakage
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 2. SCALE THE DATA (StandardScaler is better for SVMs/Linear models)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_raw)
X_test_scaled = scaler.transform(X_test_raw)

# 3. SMOTE ONLY on Training Data
counts = Counter(y_train)
minority_class_ratio = min(counts.values()) / sum(counts.values())

if minority_class_ratio < 0.45:
    smote = SMOTE(random_state=42)
    X_train_bal, y_train_bal = smote.fit_resample(X_train_scaled, y_train)
else:
    X_train_bal, y_train_bal = X_train_scaled, y_train

# 4. FEATURE SELECTION
# Using ANOVA F-value (f_classif) to find the most predictive features
# Keeping the top 15 features to reduce noise
selector = SelectKBest(score_func=f_classif, k=15)
X_train_final = selector.fit_transform(X_train_bal, y_train_bal)
X_test_final = selector.transform(X_test_scaled)

# Assign to standard variable names for modeling
X_train, y_train = X_train_final, y_train_bal
X_test = X_test_final

print("\nStep 3 Complete: Preprocessing finished.")
print(f"Final Training Shape: {X_train.shape}")
print(f"Final Test Shape: {X_test.shape}")

# ------------------------------------------
# STEP 4: Train Machine Learning Models
# ------------------------------------------
print("\n--- Training ML Models ---")

def evaluate_model_metrics(name, y_true, preds, probs=None):
    acc = accuracy_score(y_true, preds)
    prec = precision_score(y_true, preds, zero_division=0)
    rec = recall_score(y_true, preds, zero_division=0)
    f1 = f1_score(y_true, preds, zero_division=0)
    auc = "N/A"
    if probs is not None:
        try:
            auc = roc_auc_score(y_true, probs[:, 1])
        except IndexError:
            auc = roc_auc_score(y_true, probs)
        except ValueError:
            auc = roc_auc_score(y_true, probs, multi_class='ovr')
    return {
        "Model": name,
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1-Score": f1,
        "ROC-AUC": auc
    }

results_summary = []

# ==========================================
# PART A: SVM
# ==========================================
print("\n[1] Starting SVM Grid Search...")
param_grid_svm = {
    'C': [0.1, 1, 10, 100],
    'gamma': [1, 0.1, 0.01, 0.001],
    'kernel': ['rbf', 'poly', 'sigmoid']
}
grid_search_svm = GridSearchCV(
    SVC(probability=True, random_state=42),
    param_grid_svm, cv=5, scoring='accuracy', n_jobs=-1
)
grid_search_svm.fit(X_train, y_train)

svm_tuned = grid_search_svm.best_estimator_
preds_svm = svm_tuned.predict(X_test)
probs_svm = svm_tuned.predict_proba(X_test)
results_summary.append(evaluate_model_metrics("SVM (Tuned)", y_test, preds_svm, probs_svm))

# ==========================================
# PART B: Random Forest
# ==========================================
print("\n[2] Starting Random Forest Grid Search...")
param_grid_rf = {
    'n_estimators': [50, 100, 200],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5],
    'criterion': ['gini', 'entropy']
}
grid_search_rf = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid_rf, cv=5, scoring='accuracy', n_jobs=-1
)
grid_search_rf.fit(X_train, y_train)

best_rf = grid_search_rf.best_estimator_
preds_rf = best_rf.predict(X_test)
probs_rf = best_rf.predict_proba(X_test)
results_summary.append(evaluate_model_metrics("Random Forest (Tuned)", y_test, preds_rf, probs_rf))

# ==========================================
# PART C: XGBoost (Deep Tuning)
# ==========================================
print("\n[3] Starting Deep XGBoost Grid Search...")
param_grid_xgb = {
    'n_estimators': [50, 100, 150],
    'max_depth': [3, 5],
    'learning_rate': [0.01, 0.1, 0.2],
    'colsample_bytree': [0.8, 1.0],
    'reg_alpha': [0, 0.1],
    'reg_lambda': [1, 2]
}
cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
grid_search_xgb = GridSearchCV(
    XGBClassifier(eval_metric='logloss', random_state=42),
    param_grid_xgb, cv=cv_strategy, scoring='accuracy', n_jobs=-1
)
grid_search_xgb.fit(X_train, y_train)

xgb_tuned = grid_search_xgb.best_estimator_
preds_xgb = xgb_tuned.predict(X_test)
probs_xgb = xgb_tuned.predict_proba(X_test)
results_summary.append(evaluate_model_metrics("XGBoost (Tuned)", y_test, preds_xgb, probs_xgb))

# ==========================================
# PART D: Logistic Regression
# ==========================================
print("\n[4] Starting Logistic Regression Grid Search...")
param_grid_lr = {
    'C': [0.01, 0.1, 1, 10, 100],
    'penalty': ['l2']
}
grid_search_lr = GridSearchCV(
    LogisticRegression(random_state=42, max_iter=1000),
    param_grid_lr, cv=5, scoring='accuracy', n_jobs=-1
)
grid_search_lr.fit(X_train, y_train)

lr_tuned = grid_search_lr.best_estimator_
preds_lr = lr_tuned.predict(X_test)
probs_lr = lr_tuned.predict_proba(X_test)
results_summary.append(evaluate_model_metrics("Logistic Regression (Tuned)", y_test, preds_lr, probs_lr))

print("\nStep 4 Complete: Classical ML Models trained (SVM, RF, XGB, LR).")

# ------------------------------------------
# STEP 5: Train Deep Learning Baseline (ANN)
# ------------------------------------------
print("\n--- Training Deep Learning Model (ANN) ---")
# Only ANN is used, as CNN/LSTM are not structurally appropriate for standard tabular data.
def build_advanced_ann(input_dim):
    model = Sequential([
        Dense(128, activation='relu', kernel_initializer='he_normal', kernel_regularizer=l2(0.001), input_shape=(input_dim,)),
        BatchNormalization(),
        Dropout(0.3),
        Dense(64, activation='relu', kernel_initializer='he_normal', kernel_regularizer=l2(0.001)),
        BatchNormalization(),
        Dropout(0.2),
        Dense(32, activation='relu', kernel_initializer='he_normal', kernel_regularizer=l2(0.001)),
        Dense(16, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    optimizer = Adam(learning_rate=0.0005)
    model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy'])
    return model

early_stop = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=7, min_lr=0.00001)

ann_model = build_advanced_ann(X_train.shape[1])
ann_model.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=150, batch_size=16, callbacks=[early_stop, reduce_lr], verbose=0
)

probs_ann = ann_model.predict(X_test, verbose=0)
preds_ann = (probs_ann > 0.5).astype(int).flatten()
results_summary.append(evaluate_model_metrics("ANN", y_test, preds_ann, probs_ann))
print("\nStep 5 Complete: ANN trained.")

# ------------------------------------------
# STEP 6: Hybrid Models (Soft Voting & Proper Stacking)
# ------------------------------------------
print("\n--- Training Hybrid Models ---")

# HYBRID 1: Soft Voting (Simple Averaging Baseline)
print("Calculating Soft Voting Ensemble...")
soft_vote_probs = (probs_svm[:, 1] + probs_rf[:, 1] + probs_xgb[:, 1] + probs_lr[:, 1] + probs_ann.flatten()) / 5.0
soft_vote_preds = (soft_vote_probs > 0.5).astype(int)
results_summary.append(evaluate_model_metrics("Hybrid: Soft Voting", y_test, soft_vote_preds, soft_vote_probs))

# HYBRID 2: Proper K-Fold Stacking
print("Generating Out-Of-Fold (OOF) predictions for K-Fold Stacking...")
kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

meta_X_train_fold = np.zeros((X_train.shape[0], 5))

# Arrays vs Pandas safety
X_tr_np = X_train if isinstance(X_train, np.ndarray) else X_train.values
y_tr_np = y_train if isinstance(y_train, np.ndarray) else y_train.values

for train_idx, val_idx in kf.split(X_tr_np, y_tr_np):
    X_f_tr, X_f_val = X_tr_np[train_idx], X_tr_np[val_idx]
    y_f_tr, y_f_val = y_tr_np[train_idx], y_tr_np[val_idx]

    # Base models to fit in fold (reinstantiate with best params)
    fold_svm = SVC(**grid_search_svm.best_params_, probability=True, random_state=42)
    fold_rf = RandomForestClassifier(**grid_search_rf.best_params_, random_state=42)
    fold_xgb = XGBClassifier(**grid_search_xgb.best_params_, eval_metric='logloss', random_state=42)
    fold_lr = LogisticRegression(**grid_search_lr.best_params_, random_state=42, max_iter=1000)
    fold_ann = build_advanced_ann(X_f_tr.shape[1])

    # Fit base models on K-1 folds
    fold_svm.fit(X_f_tr, y_f_tr)
    fold_rf.fit(X_f_tr, y_f_tr)
    fold_xgb.fit(X_f_tr, y_f_tr)
    fold_lr.fit(X_f_tr, y_f_tr)
    fold_ann.fit(X_f_tr, y_f_tr, epochs=50, batch_size=16, verbose=0)

    # Predict on the K-th fold (OOF)
    meta_X_train_fold[val_idx, 0] = fold_svm.predict_proba(X_f_val)[:, 1]
    meta_X_train_fold[val_idx, 1] = fold_rf.predict_proba(X_f_val)[:, 1]
    meta_X_train_fold[val_idx, 2] = fold_xgb.predict_proba(X_f_val)[:, 1]
    meta_X_train_fold[val_idx, 3] = fold_lr.predict_proba(X_f_val)[:, 1]
    meta_X_train_fold[val_idx, 4] = fold_ann.predict(X_f_val, verbose=0).flatten()

# Train Meta-Model on the unbiased OOF predictions
stacking_meta_model = LogisticRegression(random_state=42, max_iter=1000)
stacking_meta_model.fit(meta_X_train_fold, y_tr_np)

# Generate final Meta-Features for the Test set using the primary trained models
meta_X_test = np.column_stack((
    probs_svm[:, 1],
    probs_rf[:, 1],
    probs_xgb[:, 1],
    probs_lr[:, 1],
    probs_ann.flatten()
))

probs_stacking = stacking_meta_model.predict_proba(meta_X_test)
preds_stacking = stacking_meta_model.predict(meta_X_test)
results_summary.append(evaluate_model_metrics("Hybrid: OOF Stacking", y_test, preds_stacking, probs_stacking))

print("\nStep 6 Complete: Hybrid models evaluated.")

# ------------------------------------------
# STEP 7: Model Evaluation + Graph + Export
# ------------------------------------------
print("\n--- Model Comparison ---")
results_df = pd.DataFrame(results_summary)
print(results_df.to_string(index=False))

plt.figure()
results_df.set_index("Model")["Accuracy"].plot(kind='bar')
plt.title("Model Accuracy Comparison")
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig("accuracy_comparison.png")

plt.figure()
results_df.set_index("Model")["F1-Score"].plot(kind='bar')
plt.title("Model F1 Score Comparison")
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig("f1_comparison.png")

plt.figure()
sns.heatmap(confusion_matrix(y_test, preds_stacking), annot=True, fmt='d', cmap='Blues')
plt.title("Stacking Hybrid Model Confusion Matrix")
plt.savefig("confusion_matrix.png")

plt.figure(figsize=(10, 8))
models_probs = {
    "SVM": probs_svm[:, 1],
    "Random Forest": probs_rf[:, 1],
    "XGBoost": probs_xgb[:, 1],
    "Logistic Regression": probs_lr[:, 1],
    "ANN": probs_ann.flatten(),
    "Stacking Hybrid": probs_stacking[:, 1]
}
for model_name, proba in models_probs.items():
    fpr, tpr, _ = roc_curve(y_test, proba)
    auc_val = roc_auc_score(y_test, proba)
    plt.plot(fpr, tpr, label=f"{model_name} (AUC = {auc_val:.3f})")

plt.plot([0, 1], [0, 1], 'k--', label="Random Guess")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.savefig("roc_curve_comparison.png")

results_df.to_csv("model_comparison.csv", index=False)

print("\nFiles saved: model_comparison.csv, accuracy_comparison.png, f1_comparison.png, confusion_matrix.png, roc_curve_comparison.png")

try:
    from google.colab import files
    print("Downloading files automatically...")
    files.download("model_comparison.csv")
    files.download("accuracy_comparison.png")
    files.download("f1_comparison.png")
    files.download("confusion_matrix.png")
    files.download("roc_curve_comparison.png")
except ImportError:
    pass