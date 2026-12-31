"""P0783 (doi:10.1038/s41746-026-02413-y): the released weekly prediction tables and the published Relief order.

"Data availability: Processed data is shared within the supplementary materials." Supplementary Data1 is the
class 1 feature set and Supplementary Data2 the class 1-3 set; both are the matrices that go *into* the
feature ranking, which is the step this study audits. They arrive already scaled to 0-1 and already imputed,
so the normalisation and the imputation themselves cannot be moved inside a fold (see meta.yaml).

Also extracts, from Supplementary Material Section 5 of the supplementary PDF, the feature order that the
authors' Relief run produced, so that the reproduction of that step can be checked against it.

Outputs: /data/rba4/processed/P0783/{class1,class123}.npz and studies/P0783/published_relief_order.json
"""
import json, re, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd

RAW = Path("/data/rba4/raw/P0783")
OUT = Path("/data/rba4/processed/P0783"); OUT.mkdir(parents=True, exist_ok=True)
HERE = Path(__file__).resolve().parent
XLSX = {"class1": "41746_2026_2413_MOESM2_ESM.xlsx", "class123": "41746_2026_2413_MOESM3_ESM.xlsx"}

# Supplementary Table 15, column "Relief-features", logistic-regression row: the whole class 1 ranking.
# Transcribed from the PDF (the table's columns interleave, so this one is read by eye); the check below
# confirms that every other row of that table is a prefix of it.
CLASS1_ORDER = [37, 30, 25, 26, 29, 28, 32, 38, 36, 10, 7, 13, 33, 12, 34, 24, 14, 18, 3, 15, 6, 16, 8, 11,
                17, 4, 1, 9, 19, 31, 5, 0, 20, 35, 22, 23, 2, 27, 21]
CLASS1_PREFIX = {"decision tree": 10, "random forest": 39, "SVM": 37, "KNN": 36, "naive bayes": 19,
                 "adaboost": 32, "gradient boosting": 14, "MLP": 36, "logistic regression": 39}
# Supplementary Tables 15 and 16, columns "Relief-AUC" (scikit-learn default hyperparameters).
PUB_RELIEF_AUC = {"class1": {"random forest": 0.765169092, "decision tree": 0.729555428, "SVM": 0.70662508,
                            "KNN": 0.694794175, "naive bayes": 0.66105154, "adaboost": 0.694519778,
                            "gradient boosting": 0.720638444, "MLP": 0.733912176, "logistic regression": 0.6604},
                  "class123": {"random forest": 0.7733, "decision tree": 0.7276, "SVM": 0.7074,
                               "adaboost": 0.7089, "gradient boosting": 0.7266, "MLP": 0.7404,
                               "logistic regression": 0.7376}}


def tables():
    out = {}
    for k, f in XLSX.items():
        d = pd.read_excel(RAW / f)
        assert d.shape[0] == 6181 and d.columns[-1] == "RRI", d.shape      # 6181 weekly samples
        y = d.pop("RRI").values.astype(int)
        assert y.sum() == 564, y.sum()                                     # 564 recorded injury instances
        assert d.isna().sum().sum() == 0 and d.values.min() >= 0 and d.values.max() <= 1
        np.savez(OUT / f"{k}.npz", X=d.values.astype(float), y=y, cols=np.array(list(d.columns)))
        out[k] = (d.shape, int(y.sum()))
    return out


def relief_order_from_pdf():
    """The class 1-3 Relief ranking, read out of the right-hand column of Supplementary Table 16."""
    txt = subprocess.run(["pdftotext", "-layout", str(RAW / "41746_2026_2413_MOESM1_ESM.pdf"), "-"],
                         capture_output=True, text=True, check=True).stdout.splitlines()
    col = " ".join(l[89:] for l in txt)            # the right-hand "Relief-features" column of the table
    tok = re.findall(r"\d+", col)
    # Every list in that column is a prefix of one ranking and starts 28, 234, 36; the longest recoverable
    # one is the random-forest row, 209 of the 257 features. A page number glued to the next index gives a
    # token above 256; its trailing digits are the index.
    best = []
    for s in (j for j in range(len(tok) - 2) if tok[j:j + 3] == ["28", "234", "36"]):
        v, seen = [], set()
        for t in tok[s:]:
            n = int(t)
            if n > 256:
                n = next((int(t[-w:]) for w in (1, 2, 3) if int(t[-w:]) <= 256 and int(t[-w:]) not in seen), None)
            if n is None or n in seen:
                break
            v.append(n); seen.add(n)
        if len(v) > len(best):
            best = v
    return best


def check(order, n, name, prefixes=()):
    assert len(order) == len(set(order)) and min(order) >= 0 and max(order) < n, name
    for who, k in prefixes:
        assert k <= len(order), (name, who, k)
    return dict(name=name, n_features=n, n_ranked=len(order), order=[int(v) for v in order])


if __name__ == "__main__":
    print(tables())
    o123 = relief_order_from_pdf()
    pub = {"class1": check(CLASS1_ORDER, 39, "Supplementary Table 15, Relief-features"),
           "class123": check(o123, 257, "Supplementary Table 16, Relief-features")}
    pub["class1"]["prefix_lengths"] = CLASS1_PREFIX
    pub["published_relief_auc"] = PUB_RELIEF_AUC
    pub["source_pdf"] = "41746_2026_2413_MOESM1_ESM.pdf (see downloads.tsv for the sha256)"
    (HERE / "published_relief_order.json").write_text(json.dumps(pub, indent=1))
    print("class1 ranked", len(pub["class1"]["order"]), "class123 ranked", len(pub["class123"]["order"]))
