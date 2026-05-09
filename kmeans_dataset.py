import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


def main() -> None:
    df = pd.read_csv("Dataset .csv", encoding="utf-8-sig")
    df.columns = df.columns.str.strip()

    yes_no_cols = [
        "Has Table booking",
        "Has Online delivery",
        "Is delivering now",
        "Switch to order menu",
    ]
    for col in yes_no_cols:
        if col in df.columns:
            df[col] = df[col].map({"Yes": 1, "No": 0})

    feature_cols = [
        "Longitude",
        "Latitude",
        "Average Cost for two",
        "Price range",
        "Aggregate rating",
        "Votes",
        "Has Table booking",
        "Has Online delivery",
        "Is delivering now",
        "Switch to order menu",
    ]
    feature_cols = [col for col in feature_cols if col in df.columns]

    X = df[feature_cols].dropna()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    k_range = range(2, 11)
    best_k = None
    best_score = -1.0
    for k in k_range:
        model = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = model.fit_predict(X_scaled)
        score = silhouette_score(X_scaled, labels)
        if score > best_score:
            best_k = k
            best_score = score

    final_model = KMeans(n_clusters=best_k, n_init=10, random_state=42)
    final_labels = final_model.fit_predict(X_scaled)
    df.loc[X.index, "cluster"] = final_labels

    df.to_csv("Dataset_with_clusters.csv", index=False)
    print(f"Best k by silhouette: {best_k} (score={best_score:.3f})")
    print("Saved Dataset_with_clusters.csv")
    print(df[["Restaurant Name", "cluster"]].head())


if __name__ == "__main__":
    main()
