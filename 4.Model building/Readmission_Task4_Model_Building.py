# Databricks notebook source
# MAGIC %md
# MAGIC # Task 4: Model building (training data only, test set untouched)

# COMMAND ----------

import os, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, cross_val_score, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
warnings.filterwarnings("ignore"); os.makedirs("output", exist_ok=True); sns.set_theme(style="whitegrid"); RS = 42

df = pd.read_csv("output/readmission_cleaned.csv")
numeric = ["age","length_of_stay","number_of_diagnoses","blood_pressure","blood_sugar_levels","previous_admissions"]
categorical = ["gender","admission_type"]
features = numeric + categorical            ## final set from Task 3 (all 8, provisional)
X_train, X_test, y_train, y_test = train_test_split(df[features], df.readmitted, test_size=.2, stratify=df.readmitted, random_state=RS)
print("Training rows:", len(X_train), "| readmitted rate:", round(y_train.mean(), 3))   ## X_test / y_test are not used below

def pipe(clf, scale=True):
    num = [("impute", SimpleImputer(strategy="median"))] + ([("scale", StandardScaler())] if scale else [])
    prep = ColumnTransformer([("num", Pipeline(num), numeric),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False))]), categorical)])
    return Pipeline([("prep", prep), ("clf", clf)])

## One set of folds for every model, so the comparison is fair
cv = StratifiedKFold(5, shuffle=True, random_state=RS)

# COMMAND ----------

# MAGIC %md
# MAGIC 1. Baseline and untuned candidates (5-fold stratified CV, ROC-AUC primary)
# MAGIC Imbalance (28.9%): class_weight="balanced" for logistic regression, tree and forest. SMOTE was not used: with no real signal it would only add synthetic noise, and it must be applied inside folds.

# COMMAND ----------

cands = {
 "Baseline (most frequent)": pipe(DummyClassifier(strategy="most_frequent")),
 "Logistic regression": pipe(LogisticRegression(max_iter=1000, class_weight="balanced")),
 "Decision tree": pipe(DecisionTreeClassifier(class_weight="balanced", random_state=RS), False),
 "Random forest": pipe(RandomForestClassifier(200, class_weight="balanced", random_state=RS, n_jobs=-1), False),
 "Gradient boosting": pipe(GradientBoostingClassifier(random_state=RS), False)}
rows, folds = [], {}
for n, m in cands.items():
    s = cross_validate(m, X_train, y_train, cv=cv, scoring=["roc_auc","average_precision","recall","precision"], return_train_score=True, n_jobs=-1)
    folds[n] = s["test_roc_auc"]
    rows.append(dict(model=n, auc_mean=s["test_roc_auc"].mean(), auc_sd=s["test_roc_auc"].std(), ap_mean=s["test_average_precision"].mean(), ap_sd=s["test_average_precision"].std(),
                     recall=s["test_recall"].mean(), precision=s["test_precision"].mean(), train_auc=s["train_roc_auc"].mean()))
untuned = pd.DataFrame(rows).set_index("model"); print(untuned.round(3))

# COMMAND ----------

# MAGIC %md
# MAGIC 2. Hyperparameter tuning (GridSearchCV on the training set, same folds)

# COMMAND ----------

grids = {
 "Logistic regression": (cands["Logistic regression"], {"clf__C": [0.001, 0.01, 0.1, 1, 10]}),
 "Decision tree": (cands["Decision tree"], {"clf__max_depth": [2, 3, 4, 6], "clf__min_samples_leaf": [10, 25, 50, 100]}),
 "Random forest": (cands["Random forest"], {"clf__n_estimators": [200], "clf__max_depth": [3, 5, 8], "clf__min_samples_leaf": [10, 25, 50]})}
tuned, trows = {}, []
for n, (m, g) in grids.items():
    gs = GridSearchCV(m, g, cv=cv, scoring="roc_auc", n_jobs=-1, return_train_score=True).fit(X_train, y_train)
    tuned[n] = gs.best_estimator_; i = gs.best_index_
    trows.append(dict(model=n, search_space=str({k.replace("clf__",""):v for k,v in g.items()}), best_params=str({k.replace("clf__",""):v for k,v in gs.best_params_.items()}),
                      untuned_auc=untuned.auc_mean[n], tuned_auc=gs.best_score_, tuned_sd=gs.cv_results_["std_test_score"][i], tuned_train_auc=gs.cv_results_["mean_train_score"][i]))
tune = pd.DataFrame(trows).set_index("model"); tune["gain"] = tune.tuned_auc - tune.untuned_auc; print(tune.round(3))

# COMMAND ----------

# MAGIC %md
# MAGIC 3. Selection: simplest model within 0.01 ROC-AUC of the best tuned model (stability and explainability matter more than a gain this small)

# COMMAND ----------

order = ["Logistic regression", "Decision tree", "Random forest"]        ## simplest first
best = tune.tuned_auc.max()
selected = next(n for n in order if tune.tuned_auc[n] >= best - 0.01)
print("Best CV AUC:", round(best, 3), "| selected:", selected)
## Is any model better than the baseline? Paired fold comparison with a 0.5 AUC baseline
for n in order:
    f = cross_val_score(tuned[n], X_train, y_train, cv=cv, scoring="roc_auc")
    print(n, "folds:", f.round(3), "| mean", f.mean().round(3), "| folds above 0.5:", int((f > 0.5).sum()), "of 5")

fig, ax = plt.subplots(figsize=(9, 4.8))
names = list(untuned.index)
ax.bar(names, untuned.auc_mean, yerr=untuned.auc_sd, color="#9DB4C0", capsize=4, label="Untuned")
ax.errorbar([names.index(n) + 0.0 for n in tune.index], tune.tuned_auc, yerr=tune.tuned_sd, fmt="D", color="#D64550", capsize=4, label="Tuned")
ax.axhline(0.5, ls="--", color="grey"); ax.set_ylim(0.4, 0.62); ax.set_ylabel("Cross-validated ROC-AUC")
ax.set_xticklabels([n.replace(" (most frequent)", "\n(most frequent)") for n in names], fontsize=8); ax.legend()
ax.set_title("Figure 8: Cross-validated ROC-AUC (mean ± SD, 5 folds); dashed line = no skill")
fig.tight_layout(); fig.savefig("output/fig8_model_comparison.png", dpi=150); plt.close(fig)

with pd.ExcelWriter("output/Readmission_Model_Building.xlsx") as xl:
    untuned.reset_index().to_excel(xl, "CV_untuned", index=False); tune.reset_index().to_excel(xl, "Tuning", index=False)
untuned.to_csv("output/model_untuned.csv"); tune.to_csv("output/model_tuned.csv")
pd.Series({"selected": selected}).to_json("output/model_selected.json")

# COMMAND ----------

# MAGIC %md
# MAGIC 4. Honest check on tuning: nested cross-validation
# MAGIC The best score of a grid search is optimistic, because the winner is picked from many settings on the same folds. Nested CV tunes inside each outer training fold and scores on outer rows the search never saw.

# COMMAND ----------

outer = StratifiedKFold(5, shuffle=True, random_state=7)
inner = StratifiedKFold(3, shuffle=True, random_state=RS)
nest = []
for n, (m, g) in grids.items():
    sc = cross_val_score(GridSearchCV(m, g, cv=inner, scoring="roc_auc", n_jobs=-1), X_train, y_train, cv=outer, scoring="roc_auc")
    nest.append(dict(model=n, nested_auc=sc.mean(), nested_sd=sc.std(), folds_above_05=int((sc > 0.5).sum())))
nested = pd.DataFrame(nest).set_index("model"); print(nested.round(3))
nested.to_csv("output/model_nested.csv")
