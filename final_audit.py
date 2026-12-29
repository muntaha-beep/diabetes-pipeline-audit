"""All experiments for the audit paper. Quote final numbers from this script only."""
import numpy as np, pandas as pd, sklearn, imblearn
from scipy import stats
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (average_precision_score as ap, roc_auc_score as auc,
    brier_score_loss as brier, balanced_accuracy_score as bacc, recall_score, precision_score)

REPEATS = 3
def models(C, iters, dt_kw, rf_kw):
    lr = make_pipeline(PolynomialFeatures(2, include_bias=False),
                       LogisticRegression(C=C, max_iter=iters, random_state=42))
    dt = DecisionTreeClassifier(criterion="entropy", random_state=42, **dt_kw)
    rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1, **rf_kw)
    return {"LR": lr, "DT": dt, "RF": rf,
            "Ensemble": VotingClassifier([("lr", lr), ("dt", dt), ("rf", rf)], voting="soft")}

def evaluate(tag, X, y, mods, groups=None, smote=False):
    """Repeated 5-fold CV. Returns one row per model, repeat and fold."""
    rows = []
    for rep in range(REPEATS):
        K = StratifiedKFold if groups is None else StratifiedGroupKFold
        for fold, (tr, te) in enumerate(K(5, shuffle=True, random_state=rep).split(X, y, groups)):
            for name, m in mods.items():
                steps = ([("smote", SMOTE(random_state=42))] if smote else [])
                pipe = Pipeline(steps + [("scale", StandardScaler()), ("model", m)])
                p = pipe.fit(X.iloc[tr], y.iloc[tr]).predict_proba(X.iloc[te])[:, 1]
                yt, hit = y.iloc[te], p >= 0.5
                rows.append(dict(experiment=tag, model=name, rep=rep, fold=fold,
                    pr_auc=ap(yt, p), roc_auc=auc(yt, p), brier=brier(yt, p),
                    bal_acc=bacc(yt, hit), recall=recall_score(yt, hit),
                    precision=precision_score(yt, hit, zero_division=0)))
    out = pd.DataFrame(rows)
    print(f"\n--- {tag} (mean and SD over {5*REPEATS} folds) ---")
    print(out.drop(columns=["experiment", "rep", "fold"]).groupby("model")
             .agg(["mean", "std"]).round(4).T.to_string())
    return out

def corrected_t(res, a="RF", b="Ensemble", metric="pr_auc"):
    """Nadeau-Bengio corrected t-test: allows for overlapping training folds."""
    w = res.pivot_table(index=["rep", "fold"], columns="model", values=metric)
    d = w[a] - w[b]; n = len(d)
    t = d.mean() / np.sqrt((1/n + 1/4) * d.var(ddof=1))
    print(f"{a} minus {b} ({metric}): {d.mean():+.4f}, p = {2*stats.t.sf(abs(t), n-1):.3f}")

def leaky(X, y):
    """Deliberately wrong: SMOTE before splitting, to measure the inflation."""
    return SMOTE(random_state=42).fit_resample(X, y)

print("Versions:", sklearn.__version__, imblearn.__version__, pd.__version__)
results = []

# ================= EHR =================
raw = pd.read_csv("diabetes_prediction_dataset.csv")
e = raw.drop_duplicates().reset_index(drop=True)
print("\nRows:", len(raw), "| after removing exact duplicates:", len(e), "| prevalence:", round(e.diabetes.mean(), 4))
print("Distinct HbA1c:", e.HbA1c_level.nunique(), "| distinct glucose:", e.blood_glucose_level.nunique())
mode = e.bmi.mode()[0]
print("Most common BMI:", mode, "share:", round(e.bmi.eq(mode).mean(), 4))
print("Smoking 'No Info' share:", round(e.smoking_history.eq("No Info").mean(), 4))
pos = (e.HbA1c_level >= 6.8) | (e.blood_glucose_level >= 220)
neg = (e.HbA1c_level <= 5.0) | e.blood_glucose_level.isin([80, 85, 90, 100, 158])
for n, m in [("sure positive", pos), ("sure negative", neg), ("rest", ~(pos | neg))]:
    print(f"{n}: {m.sum()} rows, diabetic share {e.diabetes[m].mean():.4f}")
print("Rule recall:", round(e.diabetes[pos].sum()/e.diabetes.sum(), 4))

X = pd.get_dummies(e.drop(columns="diabetes"), dtype=float); y = e.diabetes
em = models(1, 2000, dict(max_depth=14, min_samples_split=5, min_samples_leaf=2),
            dict(max_depth=16, min_samples_split=4))
full = evaluate("EHR all features", X, y, em); corrected_t(full)
nolab = evaluate("EHR no lab values", X.drop(columns=["HbA1c_level", "blood_glucose_level"]), y, em)
corrected_t(nolab)
m = ~(pos | neg)
rest = evaluate("EHR undetermined rows only", X[m].reset_index(drop=True), y[m].reset_index(drop=True), em)
inside = evaluate("EHR SMOTE inside folds", X, y, em, smote=True)
Xl, yl = leaky(X, y)
wrong = evaluate("EHR SMOTE before folds (LEAKY)", Xl, yl, em)
results += [full, nolab, rest, inside, wrong]

# ================= Sylhet =================
s = pd.read_csv("diabetes_data_upload.csv")
feats = [c for c in s.columns if c != "class"]
Z = s[feats].copy()
for c in feats:
    if c != "Age":
        Z[c] = Z[c].isin(["Yes", "Male"]).astype(float)
ys = (s["class"] == "Positive").astype(int)
pattern = Z.astype(str).agg("|".join, axis=1)
print("\nSylhet rows:", len(s), "| unique:", len(s.drop_duplicates()))
sm = models(5, 5000, dict(max_depth=8), dict(max_depth=10, min_samples_split=5))
results.append(evaluate("Sylhet random folds", Z, ys, sm))
grp = evaluate("Sylhet duplicates grouped", Z, ys, sm, groups=pattern); corrected_t(grp)
results.append(grp)

pd.concat(results).to_csv("final_results.csv", index=False)
print("\nSaved final_results.csv")
