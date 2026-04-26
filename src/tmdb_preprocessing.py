import pandas as pd
import numpy as np
import ast
from sklearn.preprocessing import MultiLabelBinarizer


def _safe_literal_eval_list(value):
    if isinstance(value, list):
        return value
    if pd.isna(value):
        return []
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return []
        try:
            parsed = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return []
        return parsed if isinstance(parsed, list) else []
    return []


def clean_tmdb_data(movies_path, credits_path=None): 
    # For TMDB 10k, credits are already merged in movies_path
    data = pd.read_csv(movies_path) 
    print("Movies shape:", data.shape)
 
    if "id" not in data.columns:
        raise ValueError("Expected column 'id' in movies CSV.")

    required_cols = [
        "director",
        "cast",
        "genres",
        "release_date",
        "original_language",
        "budget",
        "revenue",
    ]
    missing = [c for c in required_cols if c not in data.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Process director
    director_counts = data["director"].value_counts()
    top_directors = director_counts.head(30).index

    data["director"] = data["director"].apply(
        lambda x: x if x in top_directors else "Other"
    )
    data["top_director"] = (data["director"] != "Other").astype(int)
    data = pd.get_dummies(data, columns=["director"])

    # Process top 3 actors
    data["cast"] = data["cast"].apply(_safe_literal_eval_list)
    
    def get_top_actors(cast_list): 
        return cast_list[:3]

    data["top_actors"] = data["cast"].apply(get_top_actors)

    actor_mlb = MultiLabelBinarizer()
    actor_df = pd.DataFrame(
        actor_mlb.fit_transform(data["top_actors"]),
        columns=actor_mlb.classes_,
        index=data.index
    )

    actor_counts = actor_df.sum().sort_values(ascending=False)
    top_actors = actor_counts.head(50).index
    actor_df = actor_df[top_actors]

    data = pd.concat([data, actor_df], axis=1)
    data = data.drop(columns=["top_actors"]) 

    # Create "star power" feature from top director and top actor counts.
    top_actor_cols = actor_df.columns.tolist()
    data["num_top_actors"] = data[top_actor_cols].sum(axis=1)

    # Combine into single star_power feature
    data["star_power"] = data["top_director"] + data["num_top_actors"]

    # Optional: drop original actor/director one-hot columns to reduce dimensionality
    data = data.drop(columns=top_actor_cols + [c for c in data.columns if c.startswith("director_")], errors="ignore")
   
    # add release month
    data = data.dropna(subset=["release_date"])
    data["release_date"] = pd.to_datetime(data["release_date"], errors="coerce")
    data = data.dropna(subset=["release_date"]) 
    data["release_month"] = data["release_date"].dt.month
    data = pd.get_dummies(data, columns=["release_month"])

    # Process genres
    data["genres"] = data["genres"].apply(_safe_literal_eval_list)

    # Convert Genre labels to one-hot encoding
    mlb = MultiLabelBinarizer()
    genre_df = pd.DataFrame(
        mlb.fit_transform(data["genres"]),
        columns=mlb.classes_,
        index=data.index
    )

    data = pd.concat([data, genre_df], axis=1)
    data = data.drop(columns=["genres"])

    # one-hot-encode top 10 languages
    top_lang = data["original_language"].value_counts().head(10).index
    data["original_language"] = data["original_language"].apply(
        lambda x: x if x in top_lang else "Other"
    )
    data = pd.get_dummies(data, columns=["original_language"])

    # Remove empty data
    data["budget"] = pd.to_numeric(data["budget"], errors="coerce")
    data["revenue"] = pd.to_numeric(data["revenue"], errors="coerce")
    data = data.dropna(subset=["budget", "revenue"])
    data = data[data["budget"] > 0]
    data = data[data["revenue"] > 0]

    # scale revenue to improve training, scale budget as well
    data["revenue"] = np.log1p(data["revenue"])
    data["budget"] = np.log1p(data["budget"])

    # Remove unused features, erronous data
    data = data.drop(columns=[
        "cast",
        "production_companies",
        "production_countries",
        "title",
        "spoken_languages"
    ], errors="ignore")

    # Save cleaned dataset
    print("Final dataset shape:", data.shape)
    print("Remaining object columns:")
    print(data.select_dtypes(include="object").columns)

    data = data.reset_index(drop=True)
    return data