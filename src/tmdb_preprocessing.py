import pandas as pd
import numpy as np
import ast
from sklearn.preprocessing import MultiLabelBinarizer

def clean_tmdb_data(movies_path, credits_path):
    """
    Load TMDB movies and credits CSVs, merge and clean data, create features
    including star_power, one-hot encoded genres/languages/month.
    
    Returns:
        pd.DataFrame: cleaned movie dataset ready for ML.
    """

    movies = pd.read_csv(movies_path)
    credits = pd.read_csv(credits_path)

    # check if files read successfully
    print("Movies shape:", movies.shape)
    print("Credits shape:", credits.shape)

    data = movies.merge(credits, left_on="id", right_on="movie_id")

    # get movie director
    data["crew"] = data["crew"].apply(ast.literal_eval)

    def get_director(crew_list):
        for person in crew_list:
            if person["job"] == "Director":
                return person["name"]
        return "Unknown"

    data["director"] = data["crew"].apply(get_director)

    director_counts = data["director"].value_counts()
    top_directors = director_counts.head(30).index

    data["director"] = data["director"].apply(
        lambda x: x if x in top_directors else "Other"
    )

    data = pd.get_dummies(data, columns=["director"])

    # add top 3 actors as feature, encode them
    data["cast"] = data["cast"].apply(ast.literal_eval)

    def get_top_actors(cast_list):
        actors = [actor["name"] for actor in cast_list[:3]]
        return actors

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

    # Create "star power" feature: top_director and number of top actors

    data["top_director"] = data["director_Other"].apply(lambda x: 0 if x == 1 else 1)
    top_actor_cols = actor_df.columns.tolist()
    data["num_top_actors"] = data[top_actor_cols].sum(axis=1)

    # Combine into single star_power feature
    data["star_power"] = data["top_director"] + data["num_top_actors"]

    # Optional: drop original actor/director one-hot columns to reduce dimensionality
    data = data.drop(columns=top_actor_cols + [c for c in data.columns if c.startswith("director_")])

   
    # add release month
    data = data.dropna(subset=["release_date"])

    data["release_date"] = pd.to_datetime(data["release_date"])
    data["release_month"] = data["release_date"].dt.month
    data = pd.get_dummies(data, columns=["release_month"])

    # convert stringified list to normal list, then extract genres

    data["genres"] = data["genres"].apply(ast.literal_eval)

    def get_genres(genre_list):
        return [g["name"] for g in genre_list]

    data["genres"] = data["genres"].apply(get_genres)

    # Convert Genre labels to one-hot encoding, where 1 means movie has a genre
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
    data = data[data["budget"] > 0]
    data = data[data["revenue"] > 0]

    # scale revenue to improve training, scale budget as well
    data["revenue"] = np.log1p(data["revenue"])
    data["budget"] = np.log1p(data["budget"])

    # Remove unused features, erronous data
    data = data.drop(columns=[
        "cast",
        "crew",
        "keywords",
        "production_companies",
        "production_countries",
        "title_x",
        "original_title",
        "spoken_languages"
    ], errors="ignore")

    # Save cleaned dataset
    print("Final dataset shape:", data.shape)
    print("Remaining object columns:")
    print(data.select_dtypes(include="object").columns)

    data = data.reset_index(drop=True)
    return data