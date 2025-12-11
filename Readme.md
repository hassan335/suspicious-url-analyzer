Suspicious URL Analyzer

Machine-learning project for detecting phishing vs. legitimate URLs using only engineered URL, domain, and reputation features (no raw HTML/content needed).

The project trains several supervised models (Logistic Regression, Random Forest, MLP, Voting Classifier, and XGBoost) on a dataset of more than 11k URLs with 80+ numerical features, then evaluates them with stratified cross-validation and a held-out test set.

Project Structure

Suspicious-Url-Analyzer/

Code/

Code.py → Main end-to-end training & evaluation script

Data/

Training.parquet → Train split for Dataset A

Testing.parquet → Test split for Dataset A

Results/

*.png → EDA plots & confusion matrices

*.txt → Metrics summaries (if enabled in code)

README.md → Documentation

Code/ – all Python code
Data/ – input data files (not tracked in Git if large)
Results/ – automatically created graphs and evaluation outputs

Dataset

The project assumes a pre-split dataset:

Data/Training.parquet – 7,658 URLs

Data/Testing.parquet – 3,772 URLs

Each file contains:

Features – numerical columns such as:

length_url, length_hostname, nb_dots, nb_hyphens, nb_at, nb_qm, nb_and, …

domain_age, domain_registration_length

web_traffic, google_index, page_rank

hyperlink features like nb_hyperlinks, ratio_extHyperlinks, ratio_intHyperlinks, …

other lexical, host-based, WHOIS and reputation features

Label column – status

0 = Legitimate

1 = Phishing

The original string column url is not used directly for training. The model works on pre-extracted numeric features.

Requirements

Tested with:

Python 3.10+ (3.11 / 3.12 also fine)

OS: Windows / Linux / macOS

Python packages:

pandas

numpy

scikit-learn

xgboost

matplotlib

3.1 Install dependencies

From the project root:

(Optional but recommended) create and activate a virtual environment:

python -m venv .venv


Windows:

.venv\Scripts\activate


Linux/macOS:

source .venv/bin/activate


Install required packages:

pip install pandas numpy scikit-learn xgboost matplotlib


If you later add a requirements.txt file, you can instead run:

pip install -r requirements.txt


How to Run the Pipeline

4.1 Step 1 – Place data files

Make sure the following files exist:

Suspicious-Url-Analyzer/Data/Training.parquet
Suspicious-Url-Analyzer/Data/Testing.parquet

(Use your own paths / filenames if you modify the script.)

4.2 Step 2 – Run the main script

From the project root:

python Code/dataset_a_pipeline.py


What the script does end-to-end:

Load data

Reads Training.parquet and Testing.parquet from the Data/ folder.

Clean and preprocess

Drop the raw url column.

Drop constant columns (e.g., nb_or, ratio_nullHyperlinks, ratio_intRedirection, ratio_intErrors, submit_email, sfh).

Replace inf and -inf with NaN.

Fill remaining NaN values with column medians.

Map labels: "legitimate" → 0, "phishing" → 1 (if needed).

Split features/labels

X_train, y_train from the training set.

X_test, y_test from the test set.

Features include all remaining columns except status.

Scale features

Use StandardScaler from scikit-learn.

Fit scaler on X_train.

Transform both X_train and X_test to X_train_scaled and X_test_scaled.

Exploratory Data Analysis (EDA) – generate plots, saved to Results/

Class distribution (legitimate vs phishing).

URL length distribution by class.

Domain age distribution by class.

Binary phishing indicators by class (ip, suspecious_tld, shortening_service, random_domain, login_form, external_favicon).

Correlation heatmap of top correlated features.

Random Forest feature importance (top 15).

Train and evaluate models

Logistic Regression

Random Forest

Multi-Layer Perceptron (MLP)

Voting Classifier (LR + RF + MLP)

XGBoost

For each model:

Run stratified 5-fold cross-validation on the training set.

Train on the full training set.

Evaluate on the held-out test set using:

Accuracy

Precision

Recall

F1-score

ROC-AUC

Confusion matrix

Print results to the console.

Save a confusion matrix plot to Results/.

Outputs

After running dataset_a_pipeline.py, you should see:

5.1 Terminal output

For each model (example: Logistic Regression):

Logistic Regression - 5-fold CV (train set)
ACC : 0.9455 ± 0.0055
PREC: 0.9480 ± 0.0074
REC : 0.9428 ± 0.0056
F1  : 0.9454 ± 0.0055
ROC : 0.9848 ± 0.0024

Logistic Regression - Test set results
Accuracy : 0.9427
Precision: 0.9451
Recall   : 0.9401
F1-score : 0.9426
ROC-AUC  : 0.9851

Confusion matrix:
[[1783  103]
 [ 113 1773]]


Similar blocks will appear for Random Forest, MLP, Voting Classifier, and XGBoost.

5.2 Saved plots (in Results/)

Examples of expected files:

EDA plots:

eda_class_distribution.png

eda_hist_length_url_by_class.png

eda_box_domain_age_by_class.png

eda_bar_binary_features_by_class.png

eda_corr_top6_feature_pairs.png

eda_rf_feature_importance_top15.png

Confusion matrices:

logistic_regression_confusion_matrix.png

random_forest_confusion_matrix.png

mlp_confusion_matrix.png

voting_classifier_confusion_matrix.png

xgboost_confusion_matrix.png (if enabled in the code)

You can directly use these images in your report or presentation.

How to “Test” the Model

There are two main ways to test that everything works.

6.1 Reproduce the paper’s results

Run:

python Code/dataset_a_pipeline.py

Confirm that:

XGBoost accuracy on the test set is around 0.967.

False negatives for XGBoost are roughly 48 out of 1,886 phishing URLs.

Random Forest, MLP, and Logistic Regression have metrics similar to those reported in the paper.

Troubleshooting

Common issues:

Error: ModuleNotFoundError: No module named 'xgboost'
Fix: install xgboost:

pip install xgboost


Error: FileNotFoundError: Data/Training.parquet
Fix: ensure your data files are in the Data/ folder with the correct names:
Training.parquet and Testing.parquet.

Unicode / path issues on Windows
Fix: run from a simple path (no special characters) or use quotes, for example:

cd "C:\path\to\Suspicious-Url-Analyzer"
python Code\dataset_a_pipeline.py


Citation / Academic Use

If you use this project or parts of it in an academic context (course project, report, etc.), you can refer to it as:

“Suspicious URL Analyzer – Machine-learning project for phishing URL detection using engineered URL and reputation features (Logistic Regression, Random Forest, MLP, Voting, XGBoost), GitHub: Suspicious-Url-Analyzer.”