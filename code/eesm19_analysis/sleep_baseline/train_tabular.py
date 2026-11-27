"""IMU-only sleep staging baselines, leave-one-subject-out (sub-019 <-> sub-020).
GT = scorer1, code 7(artifact) 제외. 코드 해석(추정): 1=W 2=REM 3=N1 4=N2 5=N3
"""
import numpy as np, pandas as pd, lightgbm as lgb, json, warnings
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score, balanced_accuracy_score
warnings.filterwarnings("ignore")
df = pd.read_pickle("epoch_features.pkl"); df = df[df.y1 != 7].reset_index(drop=True)
META = ["sub", "ses", "epoch", "onset", "y1", "y2", "offset_h", "light", "temp", "mag_mean"]
FEATS = [c for c in df.columns if c not in META]
TASKS = {  # code -> class
    "2c W/S":        {1: 0, 2: 1, 3: 1, 4: 1, 5: 1},
    "3c W/NREM/REM": {1: 0, 2: 2, 3: 1, 4: 1, 5: 1},
    "4c W/Light/Deep/REM": {1: 0, 2: 3, 3: 1, 4: 1, 5: 2},
    "5c W/N1/N2/N3/REM":   {1: 0, 2: 4, 3: 1, 4: 2, 5: 3},
}
def metrics(y, p):
    return dict(acc=accuracy_score(y, p), bacc=balanced_accuracy_score(y, p), mf1=f1_score(y, p, average="macro"), kappa=cohen_kappa_score(y, p))
res, preds = [], {}
for task, mp in TASKS.items():
    y = df.y1.map(mp).to_numpy(); y2 = df.y2.map(mp)
    for name in ["threshold", "logreg", "lgbm"]:
        P = np.zeros(len(df), int)
        for test_sub in ["sub-019", "sub-020"]:
            tr = (df["sub"] != test_sub).to_numpy(); te = ~tr
            X = df[FEATS].fillna(0).to_numpy()
            if name == "threshold":
                if not task.startswith("2c"): break
                # 학습 subject에서 balanced acc 최대인 mag_std threshold, 나머지는 Sleep
                ths = np.quantile(df.mag_std[tr], np.linspace(.3, .99, 70))
                best = max(ths, key=lambda th: balanced_accuracy_score(y[tr], np.where(df.mag_std[tr] > th, 0, 1)))
                P[te] = np.where(df.mag_std[te] > best, 0, 1)
            elif name == "logreg":
                m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.1, class_weight="balanced"))
                m.fit(X[tr], y[tr]); P[te] = m.predict(X[te])
            else:
                m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=40,
                                       subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=1.0,
                                       class_weight="balanced", verbose=-1, random_state=0)
                m.fit(X[tr], y[tr]); P[te] = m.predict(X[te])
        else:
            r = dict(task=task, model=name, **metrics(y, P))
            for s in ["sub-019", "sub-020"]:
                k = (df["sub"] == s).to_numpy(); r[f"kappa_{s}"] = cohen_kappa_score(y[k], P[k])
            res.append(r); preds[(task, name)] = P
    ok = y2.notna().to_numpy()
    res.append(dict(task=task, model="scorer2 (inter-rater ceiling)", **metrics(y[ok], y2[ok].astype(int))))
out = pd.DataFrame(res)
pd.set_option("display.width", 200)
print(out.round(3).to_string(index=False))
out.to_csv("results_tabular.csv", index=False)
pd.to_pickle(preds, "preds_tabular.pkl")
# majority-class reference
for task, mp in TASKS.items():
    y = df.y1.map(mp); print(task, "majority acc %.3f" % (y.value_counts(normalize=True).max()))
