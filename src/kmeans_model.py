import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


def preprocess_for_clustering(data, keep_cols=None, scale=True, pca_components=None):
    if keep_cols is None:
        numeric = data.select_dtypes(include=["number"]).columns.tolist()
        keep_cols = [c for c in numeric if c != "revenue"]
    features = data.loc[:, keep_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
    X = features.values.astype(float)

    if scale:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)

    if pca_components is not None:
        pca = PCA(n_components=pca_components, random_state=42)
        X = pca.fit_transform(X)

    return X, features


def find_best_k(X, k_range=range(2, 16), random_state=42):
    X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError("X must be a 2D array-like object.")
    if X.shape[0] < 3:
        return pd.DataFrame(columns=["k", "inertia", "silhouette"])

    rows = []
    for k in k_range:
        if k >= X.shape[0] or k < 2:
            break
        km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = km.fit_predict(X)
        if len(np.unique(labels)) < 2:
            continue
        rows.append(
            {
                "k": k,
                "inertia": km.inertia_,
                "silhouette": silhouette_score(X, labels),
            }
        )
    return pd.DataFrame(rows)


def fit_kmeans(X, n_clusters, random_state=42):
    km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=20)
    km.fit(X)
    return km


def profile_clusters(df, labels, feature_cols=None, top_n=5):
    df2 = df.copy()
    df2["cluster"] = labels
    rows = []
    for c, g in df2.groupby("cluster"):
        rec = {"cluster": int(c), "size": len(g)}
        if "revenue" in g.columns:
            rec["mean_revenue"] = np.expm1(g["revenue"]).mean()
        if "budget" in g.columns:
            rec["mean_budget"] = np.expm1(g["budget"]).mean()
        genre_cols = [col for col in g.columns if "genre" in col.lower()]
        if genre_cols:
            rec["top_genres"] = ", ".join(g[genre_cols].sum().sort_values(ascending=False).head(top_n).index.tolist())
        if feature_cols:
            for f in feature_cols:
                if f in g.columns:
                    rec[f"mean_{f}"] = g[f].mean()
        rows.append(rec)
    return pd.DataFrame(rows).sort_values("cluster").reset_index(drop=True)


def add_cluster_feature(df, labels, one_hot=False):
    out = df.copy()
    out["cluster_id"] = labels
    if one_hot:
        d = pd.get_dummies(labels, prefix="cluster")
        d.index = out.index
        out = pd.concat([out, d], axis=1)
    return out
