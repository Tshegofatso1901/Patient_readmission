# Databricks notebook source
# MAGIC %md
# MAGIC # Predicting 30-Day Patient Readmission: full case study code
# MAGIC Task 1 preprocessing | Task 2 EDA | Task 3 feature selection | Task 4 model building | Task 5 evaluation
# MAGIC Run top to bottom. Set `DATA_PATH` to the CSV. Figures and tables are saved to `output/`.

# COMMAND ----------

import os, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, GridSearchCV, learning_curve
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    average_precision_score, confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay,
    PrecisionRecallDisplay, precision_recall_curve)
warnings.filterwarnings("ignore")
os.makedirs("output", exist_ok=True)
DATA_PATH = "raw.csv"
RS = 42
sns.set_theme(style="whitegrid")
def save(fig, name):
    fig.tight_layout(); fig.savefig(f"output/{name}.png", dpi=150); plt.close(fig)

# COMMAND ----------

# MAGIC %md
# MAGIC # Task 1: Data preprocessing

# COMMAND ----------

raw = pd.read_csv(DATA_PATH)
print(raw.shape); print(raw.dtypes); print(raw.describe(include="all").T)

## Audit: missing, duplicates, labels, ranges
print("Missing:\n", raw.isna().sum())
print("Duplicate rows:", raw.duplicated().sum(), "| duplicate IDs:", raw["Patient ID"].duplicated().sum())
for c in ["Gender", "Admission Type", "Readmission"]:
    print(c, raw[c].value_counts().to_dict())
ranges = {"Age": (18, 89), "Length of Stay": (1, 29), "Number of Diagnoses": (1, 9),
          "Blood Pressure": (60, 179), "Blood Sugar Levels": (51, 199), "Previous Admissions": (0, 4)}
for c, (lo, hi) in ranges.items():
    print(c, "out of range:", int(((raw[c] < lo) | (raw[c] > hi)).sum()))

## Outliers: IQR rule
for c in ranges:
    q1, q3 = raw[c].quantile([.25, .75]); i = q3 - q1
    print(c, "IQR outliers:", int(((raw[c] < q1 - 1.5*i) | (raw[c] > q3 + 1.5*i)).sum()))
## Finding: clean data, no outliers, so nothing is removed.

def clean(df):
    d = df.copy()
    d.columns = [c.strip().lower().replace(" ", "_") for c in d.columns]
    for c in ["gender", "admission_type", "readmission"]:
        d[c] = d[c].astype("string").str.strip().str.title()
    d = d.drop_duplicates().drop_duplicates(subset="patient_id")
    d["readmitted"] = (d["readmission"] == "Yes").astype(int)
    return d

df = clean(raw)
numeric = ["age", "length_of_stay", "number_of_diagnoses", "blood_pressure", "blood_sugar_levels", "previous_admissions"]
categorical = ["gender", "admission_type"]
X, y = df[numeric + categorical], df["readmitted"]

## Split BEFORE fitting any imputer / scaler
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RS)
print("Train", X_train.shape, "Test", X_test.shape, "| rate", y_train.mean().round(3), y_test.mean().round(3))

def make_prep(scale=True):
    num = [("impute", SimpleImputer(strategy="median"))] + ([("scale", StandardScaler())] if scale else [])
    return ColumnTransformer([
        ("num", Pipeline(num), numeric),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False))]), categorical)])

# COMMAND ----------

# MAGIC %md
# MAGIC # Task 2: Exploratory data analysis (training data only)

# COMMAND ----------

eda = X_train.assign(readmitted=y_train)
print(eda[numeric].describe().T.round(2))
print("Target balance:\n", y_train.value_counts(normalize=True).round(3))

## Fig 2: target balance and categorical rates
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
y_train.map({0: "No", 1: "Yes"}).value_counts().plot.bar(ax=ax[0], color=["#0E7C86", "#D64550"], rot=0)
ax[0].set_title("Readmitted within 30 days"); ax[0].set_ylabel("Patients")
for a, c in zip(ax[1:], categorical):
    eda.groupby(c)["readmitted"].mean().mul(100).plot.bar(ax=a, color="#0B3445", rot=0)
    a.set_title(f"Readmission rate by {c.replace('_', ' ')}"); a.set_ylabel("%")
fig.suptitle("Figure 2: Target balance and readmission rate by category"); save(fig, "fig2_target_categories")

## Fig 3: distributions
fig, axes = plt.subplots(2, 3, figsize=(13, 6))
for a, c in zip(axes.ravel(), numeric):
    sns.histplot(eda[c], bins=20, ax=a, color="#0E7C86"); a.set_title(c.replace("_", " "))
fig.suptitle("Figure 3: Distributions of numeric variables"); save(fig, "fig3_distributions")

## Fig 4: numeric by outcome
fig, axes = plt.subplots(2, 3, figsize=(13, 6))
for a, c in zip(axes.ravel(), numeric):
    sns.boxplot(data=eda, x="readmitted", y=c, ax=a, palette=["#0E7C86", "#D64550"])
    a.set_xticklabels(["No", "Yes"]); a.set_xlabel("Readmitted"); a.set_title(c.replace("_", " "))
fig.suptitle("Figure 4: Numeric variables by readmission outcome"); save(fig, "fig4_by_outcome")

## Fig 5: rate by count variables
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for a, c in zip(ax, ["number_of_diagnoses", "previous_admissions"]):
    eda.groupby(c)["readmitted"].mean().mul(100).plot.bar(ax=a, color="#0B3445", rot=0)
    a.set_ylabel("Readmission rate (%)"); a.set_title(c.replace("_", " "))
fig.suptitle("Figure 5: Readmission rate by diagnoses and previous admissions"); save(fig, "fig5_rate_counts")

## Fig 6: correlation heatmap
fig, ax = plt.subplots(figsize=(7, 5.5))
sns.heatmap(eda[numeric + ["readmitted"]].corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax)
ax.set_title("Figure 6: Correlation matrix"); save(fig, "fig6_correlation")
print(eda[numeric + ["readmitted"]].corr()["readmitted"].round(3))
## Interpret: read each figure and note which variables differ by outcome and which predictors overlap.

# COMMAND ----------

# MAGIC %md
# MAGIC # Task 3: Feature selection (training data only)

# COMMAND ----------

rows = []
for c in numeric:
    a, b = eda.loc[eda.readmitted == 1, c], eda.loc[eda.readmitted == 0, c]
    t, p = stats.mannwhitneyu(a, b); r, pr = stats.pointbiserialr(eda.readmitted, eda[c])
    d = (a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2)
    rows.append(dict(feature=c, test="Mann-Whitney U", statistic=t, p_value=p, effect=f"r={r:.3f}, d={d:.3f}"))
for c in categorical:
    chi, p, _, _ = stats.chi2_contingency(pd.crosstab(eda[c], eda.readmitted))
    v = np.sqrt(chi / len(eda))
    rows.append(dict(feature=c, test="Chi-square", statistic=chi, p_value=p, effect=f"Cramer V={v:.3f}"))
tests = pd.DataFrame(rows)

prep_sel = make_prep(); Xt = prep_sel.fit_transform(X_train); fn = [n.split("__")[1] for n in prep_sel.get_feature_names_out()]
mi = mutual_info_classif(Xt, y_train, discrete_features=[False]*6 + [True]*2, random_state=RS)
rf = RandomForestClassifier(300, min_samples_leaf=10, random_state=RS, n_jobs=-1).fit(Xt, y_train)
## permutation importance on rows the forest did NOT see (inner validation split), otherwise it only measures memorising
Xi, Xv, yi, yv = train_test_split(Xt, y_train, test_size=0.25, stratify=y_train, random_state=RS)
rf_in = RandomForestClassifier(300, min_samples_leaf=10, random_state=RS, n_jobs=-1).fit(Xi, yi)
perm = permutation_importance(rf_in, Xv, yv, scoring="roc_auc", n_repeats=20, random_state=RS)
l1 = LogisticRegression(penalty="l1", solver="liblinear", C=0.5, class_weight="balanced").fit(Xt, y_train)
imp = pd.DataFrame({"model_feature": fn, "mutual_info": mi, "rf_impurity": rf.feature_importances_,
                    "permutation_auc_drop": perm.importances_mean, "l1_coef": l1.coef_[0]})
print(tests.round(4)); print(imp.round(4))

fig, ax = plt.subplots(figsize=(8, 4.5))
imp.set_index("model_feature")["permutation_auc_drop"].sort_values().plot.barh(ax=ax, color="#0E7C86")
ax.set_xlabel("Drop in ROC-AUC when shuffled"); ax.set_title("Figure 7: Permutation importance (random forest, training data)")
save(fig, "fig7_importance")

## Decision table: keep a feature if at least two methods say it carries signal
sig = {}
for _, r in tests.iterrows():
    sig[r.feature] = r.p_value < 0.05
dec = []
for f in numeric + categorical:
    mf = f if f in numeric else [n for n in fn if n.startswith(f + "_")][0]
    row = imp[imp.model_feature == mf].iloc[0]
    votes = int(sig[f]) + int(row.mutual_info > 0.005) + int(row.permutation_auc_drop > 0.01) + int(abs(row.l1_coef) > 0.05)
    dec.append(dict(feature=f, p_value=round(tests.set_index("feature").p_value[f], 4), mutual_info=round(row.mutual_info, 4),
                    perm_importance=round(row.permutation_auc_drop, 4), l1_coef=round(row.l1_coef, 3), votes=votes,
                    decision="Keep" if votes >= 2 else "Drop", reason=f"{votes} of 4 methods show signal"))
dec = pd.DataFrame(dec); dec.loc[len(dec)] = ["patient_id", None, None, None, None, 0, "Drop", "Identifier, no clinical meaning"]
print(dec)
final_features = [f for f in numeric + categorical if dec.set_index("feature").decision[f] == "Keep"]
if len(final_features) == 0:
    final_features = numeric + categorical   ## no feature shows signal: keep all clinically plausible predictors and report this honestly
    print("No feature passed the 2-of-4 rule; keeping all 8 non-identifier features and testing whether any model can find signal.")
print("Final features:", final_features)
## Redundancy: any |r| > 0.8 between predictors would mean dropping one (see Figure 6).

# COMMAND ----------

# MAGIC %md
# MAGIC # Task 4: Model building (cross-validation on training data only)

# COMMAND ----------

num_f = [f for f in numeric if f in final_features]; cat_f = [f for f in categorical if f in final_features]
def prep_for(scale):
    num = [("impute", SimpleImputer(strategy="median"))] + ([("scale", StandardScaler())] if scale else [])
    parts = []
    if num_f: parts.append(("num", Pipeline(num), num_f))
    if cat_f: parts.append(("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
              ("oh", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False))]), cat_f))
    return ColumnTransformer(parts)
def pipe(clf, scale=True): return Pipeline([("prep", prep_for(scale)), ("clf", clf)])

cv = StratifiedKFold(5, shuffle=True, random_state=RS)   ## same folds for every model
candidates = {
    "Baseline (most frequent)": pipe(DummyClassifier(strategy="most_frequent")),
    "Logistic regression": pipe(LogisticRegression(max_iter=1000, class_weight="balanced")),
    "Decision tree": pipe(DecisionTreeClassifier(max_depth=4, min_samples_leaf=20, class_weight="balanced", random_state=RS), False),
    "Random forest": pipe(RandomForestClassifier(300, min_samples_leaf=10, class_weight="balanced", random_state=RS, n_jobs=-1), False),
    "Gradient boosting": pipe(GradientBoostingClassifier(random_state=RS), False)}
res = []
for n, m in candidates.items():
    s = cross_validate(m, X_train, y_train, cv=cv, scoring=["roc_auc", "average_precision", "recall"], return_train_score=True)
    res.append(dict(model=n, cv_roc_auc=f"{s['test_roc_auc'].mean():.3f} ± {s['test_roc_auc'].std():.3f}",
                    cv_avg_precision=f"{s['test_average_precision'].mean():.3f} ± {s['test_average_precision'].std():.3f}",
                    cv_recall=f"{s['test_recall'].mean():.3f}", train_roc_auc=round(s["train_roc_auc"].mean(), 3),
                    _auc=s["test_roc_auc"].mean()))
cv_tbl = pd.DataFrame(res); print(cv_tbl.drop(columns="_auc"))

## Tune two or more models on the training set only
grids = {
 "Logistic regression": (pipe(LogisticRegression(max_iter=1000, class_weight="balanced")), {"clf__C": [0.01, 0.1, 1, 10]}),
 "Decision tree": (pipe(DecisionTreeClassifier(class_weight="balanced", random_state=RS), False),
                   {"clf__max_depth": [2, 3, 4, 6], "clf__min_samples_leaf": [10, 20, 50]}),
 "Random forest": (pipe(RandomForestClassifier(200, class_weight="balanced", random_state=RS, n_jobs=-1), False),
                   {"clf__max_depth": [3, 5, 8], "clf__min_samples_leaf": [10, 25, 50]})}
tuned = {}; tune_rows = []
for n, (m, g) in grids.items():
    gs = GridSearchCV(m, g, cv=cv, scoring="roc_auc", n_jobs=-1).fit(X_train, y_train)
    tuned[n] = gs.best_estimator_
    tune_rows.append(dict(model=n, search_space=str(g), best_params=str(gs.best_params_), best_cv_auc=round(gs.best_score_, 3)))
tune_tbl = pd.DataFrame(tune_rows); print(tune_tbl)

## Select the final model on CV AUC, with simplicity as the tie-breaker (stay within 0.01 of the best)
best_auc = tune_tbl.best_cv_auc.max()
order = ["Logistic regression", "Decision tree", "Random forest"]
final_name = next(n for n in order if tune_tbl.set_index("model").best_cv_auc[n] >= best_auc - 0.01)
final_model = tuned[final_name]
print("Selected model:", final_name)

# COMMAND ----------

# MAGIC %md
# MAGIC # Task 5: Evaluation on the held-out test set (used once)

# COMMAND ----------

def metrics(m, Xa, ya, thr=0.5):
    p = m.predict_proba(Xa)[:, 1]; pr = (p >= thr).astype(int)
    return dict(accuracy=accuracy_score(ya, pr), precision=precision_score(ya, pr, zero_division=0), recall=recall_score(ya, pr),
                f1=f1_score(ya, pr), roc_auc=roc_auc_score(ya, p), avg_precision=average_precision_score(ya, p))
allm = {"Baseline": candidates["Baseline (most frequent)"].fit(X_train, y_train), **tuned}
test_tbl = pd.DataFrame({n: metrics(m, X_test, y_test) for n, m in allm.items()}).T.round(3)
train_tbl = pd.DataFrame({n: metrics(m, X_train, y_train) for n, m in allm.items()}).T.round(3)
print("TEST\n", test_tbl); print("TRAIN\n", train_tbl)
print("Train - test ROC-AUC gap:\n", (train_tbl.roc_auc - test_tbl.roc_auc).round(3))

p_test = final_model.predict_proba(X_test)[:, 1]
fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
ConfusionMatrixDisplay.from_predictions(y_test, (p_test >= .5).astype(int), display_labels=["No", "Yes"], ax=ax[0], colorbar=False)
ax[0].set_title("Confusion matrix (threshold 0.5)")
RocCurveDisplay.from_estimator(final_model, X_test, y_test, ax=ax[1]); ax[1].plot([0, 1], [0, 1], "--", color="grey"); ax[1].set_title("ROC curve")
PrecisionRecallDisplay.from_estimator(final_model, X_test, y_test, ax=ax[2]); ax[2].axhline(y_test.mean(), ls="--", color="grey"); ax[2].set_title("Precision-recall curve")
fig.suptitle(f"Figure 8: {final_name} on the test set"); save(fig, "fig8_test_evaluation")

## Threshold analysis: favour recall so fewer at-risk patients are missed
pr_, rc_, th_ = precision_recall_curve(y_test, p_test)
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(th_, pr_[:-1], label="Precision"); ax.plot(th_, rc_[:-1], label="Recall"); ax.set_xlabel("Threshold"); ax.legend()
ax.set_title("Figure 9: Precision and recall as the threshold moves"); save(fig, "fig9_threshold")
thr_rows = []
for t in np.round(np.quantile(p_test, [0.1, 0.3, 0.5, 0.7, 0.9]), 3).tolist() + [0.5]:   ## thresholds taken from the score distribution
    m_ = metrics(final_model, X_test, y_test, t); m_["flagged_pct"] = (p_test >= t).mean(); thr_rows.append(dict(threshold=t, **m_))
thr_tbl = pd.DataFrame(thr_rows).round(3); print(thr_tbl)

## Overfitting: learning curve on the training data
sizes, trs, vas = learning_curve(final_model, X_train, y_train, cv=cv, scoring="roc_auc", train_sizes=np.linspace(.2, 1, 6), n_jobs=-1)
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(sizes, trs.mean(1), "o-", label="Training"); ax.plot(sizes, vas.mean(1), "o-", label="Cross-validation")
ax.set_xlabel("Training rows"); ax.set_ylabel("ROC-AUC"); ax.legend(); ax.set_title("Figure 10: Learning curve")
save(fig, "fig10_learning_curve")

with pd.ExcelWriter("output/Readmission_Results.xlsx") as xl:
    tests.to_excel(xl, "Stat_tests", index=False); imp.to_excel(xl, "Importance", index=False); dec.to_excel(xl, "Keep_drop", index=False)
    cv_tbl.drop(columns="_auc").to_excel(xl, "CV_models", index=False); tune_tbl.to_excel(xl, "Tuning", index=False)
    test_tbl.reset_index().to_excel(xl, "Test_metrics", index=False); train_tbl.reset_index().to_excel(xl, "Train_metrics", index=False)
    thr_tbl.to_excel(xl, "Thresholds", index=False)
print("Done. Outputs in output/")
## Limitations: single hospital export, 3,000 rows, no clinical detail (diagnoses codes, medication, discharge plan),
## and acting on predictions needs human oversight so low-risk patients are not under-served.
