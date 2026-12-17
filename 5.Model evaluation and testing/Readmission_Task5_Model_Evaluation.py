# Databricks notebook source
# MAGIC %md
# MAGIC # Task 5: Model evaluation and testing
# MAGIC The test set is used once, for final numbers. The decision threshold is chosen on training data only (out-of-fold predictions).

# COMMAND ----------

import os, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict, learning_curve
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score,
    confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay, PrecisionRecallDisplay, precision_recall_curve)
warnings.filterwarnings("ignore"); os.makedirs("output", exist_ok=True); sns.set_theme(style="whitegrid"); RS = 42

df = pd.read_csv("output/readmission_cleaned.csv")
numeric = ["age","length_of_stay","number_of_diagnoses","blood_pressure","blood_sugar_levels","previous_admissions"]
categorical = ["gender","admission_type"]
X_train, X_test, y_train, y_test = train_test_split(df[numeric+categorical], df.readmitted, test_size=.2, stratify=df.readmitted, random_state=RS)

def pipe(clf, scale=True):
    num = [("impute", SimpleImputer(strategy="median"))] + ([("scale", StandardScaler())] if scale else [])
    prep = ColumnTransformer([("num", Pipeline(num), numeric),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False))]), categorical)])
    return Pipeline([("prep", prep), ("clf", clf)])

## Models with the best settings found in Task 4 (training data only)
models = {
 "Baseline": pipe(DummyClassifier(strategy="most_frequent")),
 "Logistic regression": pipe(LogisticRegression(C=10, max_iter=1000, class_weight="balanced")),
 "Decision tree (selected)": pipe(DecisionTreeClassifier(max_depth=4, min_samples_leaf=100, class_weight="balanced", random_state=RS), False),
 "Random forest": pipe(RandomForestClassifier(200, max_depth=8, min_samples_leaf=25, class_weight="balanced", random_state=RS, n_jobs=-1), False)}
for m in models.values(): m.fit(X_train, y_train)
final = models["Decision tree (selected)"]

# COMMAND ----------

# MAGIC %md
# MAGIC 1. Threshold chosen on training data: out-of-fold probabilities, target recall of about 0.70

# COMMAND ----------

cv = StratifiedKFold(5, shuffle=True, random_state=RS)
oof = cross_val_predict(pipe(DecisionTreeClassifier(max_depth=4, min_samples_leaf=100, class_weight="balanced", random_state=RS), False), X_train, y_train, cv=cv, method="predict_proba")[:, 1]
pr, rc, th = precision_recall_curve(y_train, oof)
ok = np.where(rc[:-1] >= 0.70)[0]
THR = float(th[ok[-1]]) if len(ok) else 0.5          ## highest threshold that still reaches recall 0.70 on training folds
print("Chosen threshold:", round(THR, 3), "| out-of-fold recall:", round(rc[ok[-1]], 3), "precision:", round(pr[ok[-1]], 3))

# COMMAND ----------

# MAGIC %md
# MAGIC 2. Test-set metrics (used once) for every model, at the default 0.5 threshold, plus the selected model at the chosen threshold

# COMMAND ----------

def metrics(m, X, y, thr=0.5):
    p = m.predict_proba(X)[:, 1]; yh = (p >= thr).astype(int)
    return dict(accuracy=accuracy_score(y, yh), precision=precision_score(y, yh, zero_division=0), recall=recall_score(y, yh),
                f1=f1_score(y, yh), roc_auc=roc_auc_score(y, p), avg_precision=average_precision_score(y, p))
test = pd.DataFrame({n: metrics(m, X_test, y_test) for n, m in models.items()}).T
train = pd.DataFrame({n: metrics(m, X_train, y_train) for n, m in models.items()}).T
test.loc["Decision tree @ chosen threshold"] = metrics(final, X_test, y_test, THR)
print("TEST\n", test.round(3)); print("TRAIN\n", train.round(3))
print("Train - test ROC-AUC gap:\n", (train.roc_auc - test.roc_auc.iloc[:4]).round(3))

p_test = final.predict_proba(X_test)[:, 1]
rng = np.random.RandomState(RS); aucs = []
for _ in range(1000):
    i = rng.randint(0, len(y_test), len(y_test)); aucs.append(roc_auc_score(y_test.values[i], p_test[i]))
ci = np.percentile(aucs, [2.5, 97.5]); print("Selected model test AUC 95% bootstrap CI:", ci.round(3))
cm05 = confusion_matrix(y_test, (p_test >= .5).astype(int)); cmT = confusion_matrix(y_test, (p_test >= THR).astype(int))
print("Confusion @0.5:\n", cm05, "\nConfusion @chosen:\n", cmT)

# COMMAND ----------

# MAGIC %md
# MAGIC 3. Figures: confusion matrices, ROC, precision-recall, threshold trade-off, learning curve

# COMMAND ----------

fig, ax = plt.subplots(2, 2, figsize=(10, 8.5)); ax = ax.ravel()
ConfusionMatrixDisplay(cm05, display_labels=["No","Yes"]).plot(ax=ax[0], colorbar=False, cmap="Blues"); ax[0].set_title("Confusion matrix, threshold 0.50")
ConfusionMatrixDisplay(cmT, display_labels=["No","Yes"]).plot(ax=ax[1], colorbar=False, cmap="Blues"); ax[1].set_title(f"Confusion matrix, threshold {THR:.2f}")
RocCurveDisplay.from_predictions(y_test, p_test, ax=ax[2], name=f"Tree (AUC {roc_auc_score(y_test, p_test):.3f})"); ax[2].plot([0,1],[0,1],"--",color="grey"); ax[2].set_title("ROC curve")
PrecisionRecallDisplay.from_predictions(y_test, p_test, ax=ax[3], name="Tree"); ax[3].axhline(y_test.mean(), ls="--", color="grey"); ax[3].set_title("Precision-recall curve (dashed = prevalence)")
fig.suptitle("Figure 9: Selected model on the test set"); fig.tight_layout(); fig.savefig("output/fig9_test_evaluation.png", dpi=150); plt.close(fig)

pt, rt, tt = precision_recall_curve(y_test, p_test)
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(tt, pt[:-1], label="Precision"); ax.plot(tt, rt[:-1], label="Recall"); ax.axvline(THR, ls="--", color="#D64550", label=f"Chosen threshold {THR:.2f}")
ax.set_xlabel("Decision threshold"); ax.legend(); ax.set_title("Figure 10: Precision and recall as the threshold moves (test set)")
fig.tight_layout(); fig.savefig("output/fig10_threshold.png", dpi=150); plt.close(fig)

sizes, trs, vas = learning_curve(final, X_train, y_train, cv=cv, scoring="roc_auc", train_sizes=np.linspace(.2, 1, 6), n_jobs=-1)
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(sizes, trs.mean(1), "o-", label="Training"); ax.plot(sizes, vas.mean(1), "o-", label="Cross-validation"); ax.axhline(.5, ls="--", color="grey")
ax.set_xlabel("Training rows"); ax.set_ylabel("ROC-AUC"); ax.legend(); ax.set_title("Figure 11: Learning curve of the selected tree")
fig.tight_layout(); fig.savefig("output/fig11_learning_curve.png", dpi=150); plt.close(fig)
print("Learning curve train/CV AUC:", trs.mean(1).round(3), vas.mean(1).round(3))

thr_rows = []
for t_ in [0.30, 0.40, 0.45, 0.50, 0.55, 0.60, THR]:
    m_ = metrics(final, X_test, y_test, t_); m_["flagged_share"] = float((p_test >= t_).mean()); thr_rows.append(dict(threshold=round(t_, 3), **m_))
thr = pd.DataFrame(thr_rows).drop_duplicates("threshold").sort_values("threshold"); print(thr.round(3))

tree_rules = export_text(final.named_steps["clf"], feature_names=list(final.named_steps["prep"].get_feature_names_out()), max_depth=2)
print(tree_rules)
with pd.ExcelWriter("output/Readmission_Evaluation.xlsx") as xl:
    test.reset_index().to_excel(xl, "Test_metrics", index=False); train.reset_index().to_excel(xl, "Train_metrics", index=False); thr.to_excel(xl, "Thresholds", index=False)
test.to_csv("output/eval_test.csv"); train.to_csv("output/eval_train.csv"); thr.to_csv("output/eval_thr.csv")
pd.Series(dict(THR=THR, ci_lo=ci[0], ci_hi=ci[1], oof_recall=float(rc[ok[-1]]) if len(ok) else np.nan, oof_prec=float(pr[ok[-1]]) if len(ok) else np.nan,
    tn05=cm05[0,0], fp05=cm05[0,1], fn05=cm05[1,0], tp05=cm05[1,1], tnT=cmT[0,0], fpT=cmT[0,1], fnT=cmT[1,0], tpT=cmT[1,1], n_test=len(y_test), pos=int(y_test.sum()))).to_json("output/eval_misc.json")
