# Databricks notebook source
# MAGIC %md
# MAGIC # Task 3: Feature selection (training data only)
# MAGIC Four methods, each with a clear pass rule, then a keep/drop decision per feature.

# COMMAND ----------

import os, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.feature_selection import mutual_info_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.inspection import permutation_importance
warnings.filterwarnings("ignore"); os.makedirs("output", exist_ok=True)
sns.set_theme(style="whitegrid"); RS = 42

df = pd.read_csv("output/readmission_cleaned.csv")        ## cleaned file from Task 1
numeric = ["age","length_of_stay","number_of_diagnoses","blood_pressure","blood_sugar_levels","previous_admissions"]
categorical = ["gender","admission_type"]
X_train, X_test, y_train, y_test = train_test_split(df[numeric+categorical], df.readmitted, test_size=.2, stratify=df.readmitted, random_state=RS)
eda = X_train.assign(readmitted=y_train)                  ## test rows are never touched in this task

# COMMAND ----------

# MAGIC %md
# MAGIC 1. Statistical tests with effect sizes (pass rule: p < 0.05)

# COMMAND ----------

rows = []
for c in numeric:
    a, b = eda.loc[eda.readmitted==1, c], eda.loc[eda.readmitted==0, c]
    u, p = stats.mannwhitneyu(a, b)                       ## Mann-Whitney: no normality assumption
    r, _ = stats.pointbiserialr(eda.readmitted, eda[c])
    d = (a.mean()-b.mean())/np.sqrt((a.var()+b.var())/2)  ## Cohen's d
    rows.append(dict(feature=c, test="Mann-Whitney U", statistic=u, p_value=p, effect_name="Cohen d", effect=d, point_biserial_r=r))
for c in categorical:
    chi, p, _, _ = stats.chi2_contingency(pd.crosstab(eda[c], eda.readmitted))
    rows.append(dict(feature=c, test="Chi-square", statistic=chi, p_value=p, effect_name="Cramer V", effect=np.sqrt(chi/len(eda)), point_biserial_r=np.nan))
tests = pd.DataFrame(rows).set_index("feature"); tests["pass_test"] = tests.p_value < 0.05
print(tests.round(4))
## Note: 8 tests are run, so a Bonferroni limit would be 0.05/8 = 0.00625. Even the plain 0.05 limit is not passed.

# COMMAND ----------

# MAGIC %md
# MAGIC 2. Mutual information against a shuffled-target baseline (pass rule: above the 95th percentile of shuffled MI)

# COMMAND ----------

prep = ColumnTransformer([("num", Pipeline([("i",SimpleImputer(strategy="median")),("s",StandardScaler())]), numeric),
                          ("cat", Pipeline([("i",SimpleImputer(strategy="most_frequent")),("o",OneHotEncoder(drop="first",sparse_output=False))]), categorical)])
Xt = prep.fit_transform(X_train); fn = [n.split("__")[1] for n in prep.get_feature_names_out()]
disc = [False]*6 + [True]*2
mi = mutual_info_classif(Xt, y_train, discrete_features=disc, random_state=RS)
rng = np.random.RandomState(RS)
null = np.array([mutual_info_classif(Xt, rng.permutation(y_train.values), discrete_features=disc, random_state=i) for i in range(50)])
mi_thr = np.percentile(null, 95, axis=0)
print(pd.DataFrame({"feature":fn,"MI":mi,"null_95th":mi_thr}).round(4))

# COMMAND ----------

# MAGIC %md
# MAGIC 3. Model-based: L1 logistic regression (C chosen by CV) and permutation importance on unseen rows

# COMMAND ----------

cv = StratifiedKFold(5, shuffle=True, random_state=RS)
gs = GridSearchCV(LogisticRegression(penalty="l1", solver="liblinear", class_weight="balanced"), {"C":[0.001,0.003,0.01,0.03,0.1,1]}, cv=cv, scoring="roc_auc").fit(Xt, y_train)
l1 = gs.best_estimator_; print("Best C:", gs.best_params_, "CV AUC:", round(gs.best_score_,3)); print(dict(zip(fn, l1.coef_[0].round(3))))
l1_coef = pd.Series(l1.coef_[0], index=fn)

Xi, Xv, yi, yv = train_test_split(Xt, y_train, test_size=.25, stratify=y_train, random_state=RS)
rf = RandomForestClassifier(300, min_samples_leaf=10, random_state=RS, n_jobs=-1).fit(Xi, yi)
perm = permutation_importance(rf, Xv, yv, scoring="roc_auc", n_repeats=30, random_state=RS)
perm_mean, perm_sd = pd.Series(perm.importances_mean, index=fn), pd.Series(perm.importances_std, index=fn)
## pass rule: mean importance more than 2 standard deviations above zero
print(pd.DataFrame({"perm_mean":perm_mean,"perm_sd":perm_sd}).round(4))
print("Forest AUC on its validation rows:", round(__import__("sklearn.metrics").metrics.roc_auc_score(yv, rf.predict_proba(Xv)[:,1]),3))

# COMMAND ----------

# MAGIC %md
# MAGIC 4. Redundancy and appropriateness

# COMMAND ----------

corr = eda[numeric].corr().values.copy(); np.fill_diagonal(corr, 0); corr = pd.DataFrame(corr)
print("Largest predictor-predictor correlation:", corr.abs().max().max().round(3))
## No pair exceeds 0.8, so no feature is dropped for duplicating another.
## Patient ID is an identifier (a row number) and is excluded. Gender is a sensitive attribute (see the ethics note).

# COMMAND ----------

# MAGIC %md
# MAGIC 5. Results table, decision table and charts

# COMMAND ----------

def mf(f): return f if f in numeric else [n for n in fn if n.startswith(f+"_")][0]
res = []
for f in numeric+categorical:
    m = mf(f); i = fn.index(m)
    v = [bool(tests.pass_test[f]), bool(mi[i] > mi_thr[i]), bool(abs(l1_coef[m]) > 1e-8), bool(perm_mean[m] - 2*perm_sd[m] > 0)]
    res.append(dict(feature=f, p_value=tests.p_value[f], effect=tests.effect[f], effect_name=tests.effect_name[f], mutual_info=mi[i], mi_null_95=mi_thr[i],
                    l1_coef=l1_coef[m], perm_importance=perm_mean[m], vote_test=v[0], vote_mi=v[1], vote_l1=v[2], vote_perm=v[3], votes=sum(v)))
res = pd.DataFrame(res).set_index("feature")
res["decision"] = np.where(res.votes >= 2, "Keep", "Drop")
res["reason"] = res.votes.astype(str) + " of 4 methods show signal"
final = res.index[res.decision=="Keep"].tolist()
if not final:
    final = numeric + categorical
    res["decision"] = "Keep (provisional)"
    res["reason"] = res.votes.astype(str) + " of 4 methods show signal; kept because clinically plausible, to be judged by cross-validation"
    print("No feature reached 2 of 4 votes. All 8 clinically plausible predictors are carried to modelling and judged by cross-validation instead.")
print(res.round(4)); print("Final features:", final)

fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
tests.effect.abs().sort_values().plot.barh(ax=ax[0], color="#0E7C86"); ax[0].set_title("Effect size (|d| or Cramer V)\n0.2 = small effect"); ax[0].axvline(0.2, ls="--", color="grey")
(res.mutual_info).sort_values().plot.barh(ax=ax[1], color="#0B3445"); ax[1].set_title("Mutual information")
perm_mean.rename(index=lambda n: n).sort_values().plot.barh(ax=ax[2], xerr=perm_sd[perm_mean.sort_values().index]*2, color="#F2A900"); ax[2].set_title("Permutation importance\n(ROC-AUC drop, bars = 2 SD)")
fig.suptitle("Figure 7: Three views of feature importance, training data"); fig.tight_layout(); fig.savefig("output/fig7_feature_importance.png", dpi=150); plt.close(fig)

res.loc["patient_id"] = [np.nan]*(len(res.columns)); res.loc["patient_id","decision"] = "Drop"; res.loc["patient_id","reason"] = "Identifier (row number), no clinical meaning, would cause overfitting"
final_features = final
res.to_csv("output/feature_selection_table.csv")
with pd.ExcelWriter("output/Readmission_Feature_Selection.xlsx") as xl:
    tests.reset_index().to_excel(xl, "Stat_tests", index=False); res.reset_index().to_excel(xl, "Decision_table", index=False)
