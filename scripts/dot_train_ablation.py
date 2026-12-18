"""One paired TRAIN diagnostic per invocation. Never downloads, saves or submits."""
import sys
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold
from sklearn.metrics import balanced_accuracy_score
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline

VARIANTS = {"22A": {"lowercase": True}, "22B": {"sublinear_tf": True},
            "22C": {"analyzer": "char_wb"}}

def paired(data, column, variant):
    if column in {"prompt_id", "id", "model", "prompt"} or data[column].isna().any():
        raise ValueError("Use verified response text only")
    X, y, groups = data[column], data.model, data.prompt_id
    scores = []
    for change in ({}, VARIANTS[variant]):
        opts = dict(analyzer="char", ngram_range=(3, 4), lowercase=False,
                    min_df=2, max_features=30000)
        opts.update(change)
        pred = y.copy()
        for train, valid in GroupKFold(5).split(X, y, groups):
            pipe = make_pipeline(TfidfVectorizer(**opts), LinearSVC(random_state=42, max_iter=5000))
            pipe.fit(X.iloc[train], y.iloc[train])
            pred.iloc[valid] = pipe.predict(X.iloc[valid])
        scores.append(balanced_accuracy_score(y, pred))
    return dict(base=scores[0], candidate=scores[1], delta=scores[1]-scores[0])

if __name__ == "__main__":
    path, column, variant = sys.argv[1:]
    df = pd.read_csv(path)
    if (len(df) != 2699 or df.id.nunique() != 2699 or df.model.nunique() != 18
            or df.prompt_id.nunique() != 150 or df[["model", "prompt_id"]].isna().any().any()):
        raise ValueError("Unexpected TRAIN contract")
    print(paired(df, column, variant))
