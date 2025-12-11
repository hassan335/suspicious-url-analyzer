import os
from pathlib import Path
from xgboost import XGBClassifier
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)
import matplotlib
matplotlib.use("Agg")   # use non-interactive backend (no Tkinter)

import matplotlib.pyplot as plt

import os



BASE_DIR = Path(__file__).resolve().parents[1]   # .../SuspiciousURLAnalyzer
DATA_DIR = BASE_DIR / "Data"
RESULTS_DIR = BASE_DIR / "Graphs"
os.makedirs(RESULTS_DIR, exist_ok=True)
FRESULTS_DIR = BASE_DIR / "Results"
os.makedirs(FRESULTS_DIR, exist_ok=True)

from sklearn.metrics import ConfusionMatrixDisplay

def save_confusion_matrix(cm, model_name, results_dir):
  
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Legitimate (0)", "Phishing (1)"],
    )

    fig, ax = plt.subplots(figsize=(4, 4))
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"{model_name} - Confusion Matrix")
    plt.tight_layout()

    out_path = results_dir / f"{model_name.lower().replace(' ', '_')}_confusion_matrix.png"
    plt.savefig(out_path)
    plt.close(fig)

    print(f"Saved {model_name} confusion matrix plot to:", out_path)


TRAIN_PATH = DATA_DIR / "Testing.parquet"
TEST_PATH = DATA_DIR / "Training.parquet"

TARGET_COL = "status"   # label column in Dataset A
URL_COL = "url"



train_file = "../Data/Training.parquet"
test_file  = "../Data/Testing.parquet"

train = pd.read_parquet(train_file)
test  = pd.read_parquet(test_file)


# Columns you want to drop from both train and test
# 1. Start with url as irrelevant
cols_to_drop = ["url"]

# 2. Dynamically find constant columns in train
constant_cols = [c for c in train.columns if train[c].nunique(dropna=False) == 1]

# 3. Add them to drop list
cols_to_drop = cols_to_drop + constant_cols

print("Dropping columns:", cols_to_drop)

# 4. Drop from train and test (ignore if any not present)
train = train.drop(columns=[c for c in cols_to_drop if c in train.columns])
test  = test.drop(columns=[c for c in cols_to_drop if c in test.columns])



# Checking missing values started

# print("\nTrain - missing PERCENT per column:")
# print((train.isna().mean() * 100).round(2).to_string())



# print("\nTest - missing PERCENT per column:")
# print((test.isna().mean() * 100).round(2).to_string())

# Checking missing values ends

# Checking the NaNs

# print("Total NaNs in train:", train.isna().sum().sum())
# print("Total NaNs in test :", test.isna().sum().sum())


# Checking the NaNs

#Converting the missing values into phishing → 1 and legitimate → 0
train["status"] = (train["status"] == "phishing").astype(int)
test["status"]  = (test["status"] == "phishing").astype(int)

#Converting the missing values into phishing → 1 and legitimate → 0


#Checking inf values and filling them with median of column  


train.replace([np.inf, -np.inf], np.nan, inplace=True)
train.fillna(train.median(), inplace=True)

# Handle inf / -inf in test
test.replace([np.inf, -np.inf], np.nan, inplace=True)
test.fillna(test.median(), inplace=True)

#Checking inf/-inf values and filling them with median of column

# Checking Categorical (non-numeric) columns
cat_cols = train.select_dtypes(include=["object", "bool"]).columns.tolist()
print("Categorical columns:", cat_cols)



# EDA Starts


# URL Lenth Histogram by class difference Starts



legit = train[train["status"] == 0]
phish = train[train["status"] == 1]

plt.figure()
plt.hist(legit["length_url"], bins=40, alpha=0.5, label="Legitimate")
plt.hist(phish["length_url"], bins=40, alpha=0.5, label="Phishing")
plt.xlabel("URL length")
plt.ylabel("Count")
plt.title("Distribution of URL length by class")
plt.legend()
plt.tight_layout()

plt.savefig(RESULTS_DIR / "eda_hist_length_url_by_class.png")
plt.close()

# URL Lenth Histogram by class difference Ends


# Box Plot Domain Age by clss starts

data_legit_age = train[train["status"] == 0]["domain_age"]
data_phish_age = train[train["status"] == 1]["domain_age"]

plt.figure()
plt.boxplot([data_legit_age, data_phish_age],
            labels=["Legitimate", "Phishing"])
plt.ylabel("Domain age (days)")
plt.title("Domain age distribution by class")
plt.tight_layout()

plt.savefig(RESULTS_DIR / "eda_box_domain_age_by_class.png")
plt.close()

# Box Plot Domain Age by clss Ends

# Bar-Chart Binary Phising Indicators by class starts

binary_cols = [
    "ip",
    "suspecious_tld",
    "shortening_service",
    "random_domain",
    "login_form",
    "external_favicon",
]

group_means = train.groupby("status")[binary_cols].mean().T  # features x 2

plt.figure(figsize=(8, 5))
ax = group_means.plot(kind="bar")
ax.set_xlabel("Feature")
ax.set_ylabel("Proportion with value 1")
ax.set_title("Binary phishing indicators by class")
plt.tight_layout()

plt.savefig(RESULTS_DIR / "eda_bar_binary_features_by_class.png")
plt.close()


# Bar-charts Binary Phising Indicators by class ends

# Starts Binary Status Class Distribution plot starts



# Count of each class
class_counts = train["status"].value_counts().sort_index()  # 0 then 1

labels = ["Legitimate (0)", "Phishing (1)"]
values = [class_counts.get(0, 0), class_counts.get(1, 0)]

plt.figure()
plt.bar(labels, values)
plt.ylabel("Number of URLs")
plt.title("Class distribution: legitimate vs phishing")
plt.tight_layout()

plt.savefig(RESULTS_DIR / "eda_class_distribution.png")
plt.close()

print("Saved class distribution plot to:", RESULTS_DIR / "eda_class_distribution.png")


# Ends Binary Status Class Distribution plot starts

# Co-relation Heat Map for Important features Starts

# 1. Only feature columns (drop label)
features_only = train.drop(columns=["status"])

# 2. Correlation matrix (absolute values)
corr = features_only.corr().abs()

# 3. Upper triangle only (no duplicates, no self-corr)
upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))

# 4. Sort all pairs by correlation value (descending)
pairs = upper.stack().sort_values(ascending=False)

# 5. Collect exactly 6 unique features from the top-correlated pairs
top_features = []
for (f1, f2), val in pairs.items():
    for f in (f1, f2):
        if f not in top_features:
            top_features.append(f)
            if len(top_features) == 6:
                break
    if len(top_features) == 6:
        break

print("Top 6 correlated features (unique):", top_features)

# 6. Correlation matrix for these 6 features
corr_top6 = features_only[top_features].corr()

# 7. Plot and save heatmap
plt.figure(figsize=(6, 5))
im = plt.imshow(corr_top6, interpolation="nearest")
plt.colorbar(im, fraction=0.046, pad=0.04)

plt.xticks(range(len(top_features)), top_features, rotation=45, ha="right")
plt.yticks(range(len(top_features)), top_features)
plt.title("Correlation matrix (top 6 highly correlated features)")
plt.tight_layout()

out_path = RESULTS_DIR / "eda_corr_top6_feature_pairs.png"
plt.savefig(out_path)
plt.close()

print("Saved top-6 feature correlation heatmap to:", out_path)

# Co-relation Heat Map for Important features Ends

# Dropping Highly Co-related features from test and train starts

high_corr_drop = ["nb_eq", "longest_word_path", "avg_word_host"]  # example choice

train = train.drop(columns=[c for c in high_corr_drop if c in train.columns])
test  = test.drop(columns=[c for c in high_corr_drop if c in test.columns])



# Dropping Highly Co-related features from test and train ends


# Splitting X and Y starts

feature_cols = [c for c in train.columns if c != "status"]

X_train = train[feature_cols]
X_test  = test[feature_cols]

y_train = train["status"]
y_test  = test["status"]

# Splitting X and Y ends

# Feature Importance Plot using RF Starts

# 1. Train a simple RandomForest on unscaled features
rf = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced_subsample",
)
rf.fit(X_train, y_train)

importances = rf.feature_importances_
indices = np.argsort(importances)[::-1]   # sort descending

# Choose how many top features to show (e.g., 15)
top_k = 15
top_indices = indices[:top_k]
top_features = [feature_cols[i] for i in top_indices]
top_importances = importances[top_indices]

print("Top feature importances:")
for name, val in zip(top_features, top_importances):
    print(f"{name}: {val:.4f}")

# 2. Plot and save bar chart
plt.figure(figsize=(8, 5))
plt.barh(range(top_k), top_importances[::-1])  # reverse for nice order
plt.yticks(range(top_k), top_features[::-1])
plt.xlabel("Feature importance")
plt.title("Random Forest feature importance (top 15)")
plt.tight_layout()

out_path = RESULTS_DIR / "eda_rf_feature_importance_top15.png"
plt.savefig(out_path)
plt.close()

print("Saved feature importance plot to:", out_path)

# Feature Importance Plot using RF endss





# Starts Scale features with StandardScaler
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

#back to DataFrame with same column names
X_train_scaled = pd.DataFrame(X_train_scaled, columns=feature_cols)
X_test_scaled  = pd.DataFrame(X_test_scaled,  columns=feature_cols)

#print(X_train_scaled.head())
# print(X_train_scaled.info())

# Ends Scale features with StandardScaler


# Setting up CV and evaluate Logistic Regression starts

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

log_reg = LogisticRegression(
    max_iter=1000,
    n_jobs=-1,
    class_weight="balanced",
)

# ---- 1) Stratified cross-validation on TRAIN ----
scoring = {
    "acc": "accuracy",
    "prec": "precision",
    "rec": "recall",
    "f1": "f1",
    "roc": "roc_auc",
}

cv_results = cross_validate(
    log_reg,
    X_train_scaled,
    y_train,
    cv=cv,
    scoring=scoring,
    return_train_score=False,
)

# ---- 2) Fit on full TRAIN and evaluate on TEST ----
log_reg.fit(X_train_scaled, y_train)

y_pred = log_reg.predict(X_test_scaled)
y_proba = log_reg.predict_proba(X_test_scaled)[:, 1]

cm = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred)
save_confusion_matrix(cm, "Logistic Regression", RESULTS_DIR)

# ---- 3) Save everything to a file ----
logreg_results_path = FRESULTS_DIR / "logreg_results.txt"

with open(logreg_results_path, "w") as f:
    f.write("Logistic Regression - 5-fold CV (train set)\n")
    for key in scoring.keys():
        scores = cv_results[f"test_{key}"]
        f.write(f"{key.upper():4}: {scores.mean():.4f} ± {scores.std():.4f}\n")

    f.write("\nLogistic Regression - Test set results\n")
    f.write(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}\n")
    f.write(f"Precision: {precision_score(y_test, y_pred):.4f}\n")
    f.write(f"Recall   : {recall_score(y_test, y_pred):.4f}\n")
    f.write(f"F1-score : {f1_score(y_test, y_pred):.4f}\n")
    f.write(f"ROC-AUC  : {roc_auc_score(y_test, y_proba):.4f}\n")

    f.write("\nConfusion matrix:\n")
    f.write(np.array2string(cm))
    f.write("\n\nClassification report:\n")
    f.write(report)

print("Saved Logistic Regression results to:", logreg_results_path)

# Setting up CV and evaluate Logistic Regression ends

# Setting up CV and evaluate RF Starts


rf = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced_subsample",
)

# ---- 1) Stratified cross-validation on TRAIN ----
rf_cv_results = cross_validate(
    rf,
    X_train_scaled,
    y_train,
    cv=cv,
    scoring=scoring,
    return_train_score=False,
)

# ---- 2) Fit on full TRAIN and evaluate on TEST ----
rf.fit(X_train_scaled, y_train)

rf_y_pred = rf.predict(X_test_scaled)
rf_y_proba = rf.predict_proba(X_test_scaled)[:, 1]

rf_cm = confusion_matrix(y_test, rf_y_pred)
rf_report = classification_report(y_test, rf_y_pred)

# ---- 3) Save metrics + confusion matrix + report to file ----
rf_results_path = FRESULTS_DIR / "rf_results.txt"

with open(rf_results_path, "w") as f:
    f.write("Random Forest - 5-fold CV (train set)\n")
    for key in scoring.keys():
        scores = rf_cv_results[f"test_{key}"]
        f.write(f"{key.upper():4}: {scores.mean():.4f} ± {scores.std():.4f}\n")

    f.write("\nRandom Forest - Test set results\n")
    f.write(f"Accuracy : {accuracy_score(y_test, rf_y_pred):.4f}\n")
    f.write(f"Precision: {precision_score(y_test, rf_y_pred):.4f}\n")
    f.write(f"Recall   : {recall_score(y_test, rf_y_pred):.4f}\n")
    f.write(f"F1-score : {f1_score(y_test, rf_y_pred):.4f}\n")
    f.write(f"ROC-AUC  : {roc_auc_score(y_test, rf_y_proba):.4f}\n")

    f.write("\nConfusion matrix:\n")
    f.write(np.array2string(rf_cm))
    f.write("\n\nClassification report:\n")
    f.write(rf_report)

print("Saved Random Forest results to:", rf_results_path)

# ---- 4) Save confusion matrix plot ----
save_confusion_matrix(rf_cm, "Random Forest", RESULTS_DIR)

# Setting up CV and evaluate RF Starts


# Setting up CV and evaluate MLP Starts

mlp = MLPClassifier(
    hidden_layer_sizes=(64, 32),  # two hidden layers
    activation="relu",
    solver="adam",
    alpha=1e-4,                   # L2 regularization
    learning_rate="adaptive",
    max_iter=200,
    random_state=42,
    early_stopping=True,          # stop if no improvement
    n_iter_no_change=10,
)

# ---- 1) Stratified cross-validation on TRAIN ----
mlp_cv_results = cross_validate(
    mlp,
    X_train_scaled,
    y_train,
    cv=cv,               # reuse StratifiedKFold(...)
    scoring=scoring,     # reuse {"acc", "prec", "rec", "f1", "roc"}
    return_train_score=False,
)

# ---- 2) Fit on full TRAIN and evaluate on TEST ----
mlp.fit(X_train_scaled, y_train)

mlp_y_pred = mlp.predict(X_test_scaled)
mlp_y_proba = mlp.predict_proba(X_test_scaled)[:, 1]

mlp_cm = confusion_matrix(y_test, mlp_y_pred)
mlp_report = classification_report(y_test, mlp_y_pred)

# ---- 3) Save metrics + confusion matrix + report to file ----
mlp_results_path = FRESULTS_DIR / "mlp_results.txt"

with open(mlp_results_path, "w") as f:
    f.write("MLP (Neural Network) - 5-fold CV (train set)\n")
    for key in scoring.keys():
        scores = mlp_cv_results[f"test_{key}"]
        f.write(f"{key.upper():4}: {scores.mean():.4f} ± {scores.std():.4f}\n")

    f.write("\nMLP - Test set results\n")
    f.write(f"Accuracy : {accuracy_score(y_test, mlp_y_pred):.4f}\n")
    f.write(f"Precision: {precision_score(y_test, mlp_y_pred):.4f}\n")
    f.write(f"Recall   : {recall_score(y_test, mlp_y_pred):.4f}\n")
    f.write(f"F1-score : {f1_score(y_test, mlp_y_pred):.4f}\n")
    f.write(f"ROC-AUC  : {roc_auc_score(y_test, mlp_y_proba):.4f}\n")

    f.write("\nConfusion matrix:\n")
    f.write(np.array2string(mlp_cm))
    f.write("\n\nClassification report:\n")
    f.write(mlp_report)

print("Saved MLP results to:", mlp_results_path)

# ---- 4) Save confusion matrix plot ----
save_confusion_matrix(mlp_cm, "MLP", RESULTS_DIR)

# Setting up CV and evaluate MLP ends


# Setting up CV for Voting Classifier Starts



v_log_reg = LogisticRegression(
    max_iter=1000,
    n_jobs=-1,
    class_weight="balanced",
)

v_rf = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced_subsample",
)

v_mlp = MLPClassifier(
    hidden_layer_sizes=(64, 32),
    activation="relu",
    solver="adam",
    alpha=1e-4,
    learning_rate="adaptive",
    max_iter=200,
    random_state=42,
    early_stopping=True,
    n_iter_no_change=10,
)

voting_clf = VotingClassifier(
    estimators=[
        ("lr", v_log_reg),
        ("rf", v_rf),
        ("mlp", v_mlp),
    ],
    voting="soft",   # use predicted probabilities
    n_jobs=-1,
)

# ---------------------------------------------------------
# 1) Stratified 5-fold CV on TRAIN
# ---------------------------------------------------------

voting_cv_results = cross_validate(
    voting_clf,
    X_train_scaled,
    y_train,
    cv=cv,           # reuse StratifiedKFold
    scoring=scoring, # reuse {"acc", "prec", "rec", "f1", "roc"}
    return_train_score=False,
)

# ---------------------------------------------------------
# 2) Fit on full TRAIN and evaluate on TEST
# ---------------------------------------------------------

voting_clf.fit(X_train_scaled, y_train)

vote_y_pred = voting_clf.predict(X_test_scaled)
vote_y_proba = voting_clf.predict_proba(X_test_scaled)[:, 1]

vote_cm = confusion_matrix(y_test, vote_y_pred)
vote_report = classification_report(y_test, vote_y_pred)

# ---------------------------------------------------------
# 3) Save metrics + confusion matrix + report to file
# ---------------------------------------------------------

voting_results_path = FRESULTS_DIR / "voting_results.txt"

with open(voting_results_path, "w") as f:
    f.write("Voting Classifier (LR + RF + MLP) - 5-fold CV (train set)\n")
    for key in scoring.keys():
        scores = voting_cv_results[f"test_{key}"]
        f.write(f"{key.upper():4}: {scores.mean():.4f} ± {scores.std():.4f}\n")

    f.write("\nVoting Classifier - Test set results\n")
    f.write(f"Accuracy : {accuracy_score(y_test, vote_y_pred):.4f}\n")
    f.write(f"Precision: {precision_score(y_test, vote_y_pred):.4f}\n")
    f.write(f"Recall   : {recall_score(y_test, vote_y_pred):.4f}\n")
    f.write(f"F1-score : {f1_score(y_test, vote_y_pred):.4f}\n")
    f.write(f"ROC-AUC  : {roc_auc_score(y_test, vote_y_proba):.4f}\n")

    f.write("\nConfusion matrix:\n")
    f.write(np.array2string(vote_cm))
    f.write("\n\nClassification report:\n")
    f.write(vote_report)

print("Saved Voting Classifier results to:", voting_results_path)

save_confusion_matrix(vote_cm, "Voting Classifier", RESULTS_DIR)
# Setting up CV for Voting Classifier Ends


xgb_clf = XGBClassifier(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="binary:logistic",
    eval_metric="logloss",    # avoids warnings
    n_jobs=-1,
    random_state=42,
)

# ---- 1) Stratified cross-validation on TRAIN ----
xgb_cv_results = cross_validate(
    xgb_clf,
    X_train_scaled,   # you can also use X_train if you prefer unscaled
    y_train,
    cv=cv,
    scoring=scoring,  # {"acc","prec","rec","f1","roc"}
    return_train_score=False,
)

# ---- 2) Fit on full TRAIN and evaluate on TEST ----
xgb_clf.fit(X_train_scaled, y_train)

xgb_y_pred = xgb_clf.predict(X_test_scaled)
xgb_y_proba = xgb_clf.predict_proba(X_test_scaled)[:, 1]

xgb_cm = confusion_matrix(y_test, xgb_y_pred)
xgb_report = classification_report(y_test, xgb_y_pred)

print("XGBoost - Confusion matrix:\n", xgb_cm)

# ---- 3) Save metrics + confusion matrix + report to file ----
xgb_results_path = FRESULTS_DIR / "xgb_results.txt"

with open(xgb_results_path, "w") as f:
    f.write("XGBoost - 5-fold CV (train set)\n")
    for key in scoring.keys():
        scores = xgb_cv_results[f"test_{key}"]
        f.write(f"{key.upper():4}: {scores.mean():.4f} ± {scores.std():.4f}\n")

    f.write("\nXGBoost - Test set results\n")
    f.write(f"Accuracy : {accuracy_score(y_test, xgb_y_pred):.4f}\n")
    f.write(f"Precision: {precision_score(y_test, xgb_y_pred):.4f}\n")
    f.write(f"Recall   : {recall_score(y_test, xgb_y_pred):.4f}\n")
    f.write(f"F1-score : {f1_score(y_test, xgb_y_pred):.4f}\n")
    f.write(f"ROC-AUC  : {roc_auc_score(y_test, xgb_y_proba):.4f}\n")

    f.write("\nConfusion matrix:\n")
    f.write(np.array2string(xgb_cm))
    f.write("\n\nClassification report:\n")
    f.write(xgb_report)

print("Saved XGBoost results to:", xgb_results_path)

# ---- 4) Save confusion matrix plot ----
save_confusion_matrix(xgb_cm, "XGBoost", RESULTS_DIR)