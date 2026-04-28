import pandas as pd
from src.tmdb_preprocessing import clean_tmdb_data

def merge_features(raw_tmdb_path, nlp_features_path, output_path):
    
    # Clean the raw data from tmdb
    tmdb_df = clean_tmdb_data(raw_tmdb_path)
    
    # Load NLP features
    nlp_df = pd.read_csv(nlp_features_path)
    
    # Drop redundant or non-numerical columns from the NLP dataframe
    nlp_df = nlp_df.drop(columns=['title', 'trailer_video_id'], errors='ignore')
    
    # Drop duplicates to prevent row explosion
    tmdb_df = tmdb_df.drop_duplicates(subset=['id'])
    nlp_df = nlp_df.drop_duplicates(subset=['id'])
    
    # Inner join ensures we only keep movies that successfully passed both pipelines
    final_df = pd.merge(tmdb_df, nlp_df, on='id', how='inner')
    
    # Drop non-ML columns
    final_df = final_df.drop(columns=['id', 'release_date'], errors='ignore')
    
    print(f"Final merged dataset shape: {final_df.shape}")
    
    # Save the finalized dataset
    final_df.to_csv(output_path, index=False)
    print(f"Successfully saved ML-ready augmented dataset to: {output_path}")
    
    return final_df

if __name__ == "__main__":
    import os
    os.makedirs("data/processed", exist_ok=True)
    
    raw_tmdb = "data/raw/tmdb_10000_movies.csv"
    nlp_feats = "data/processed/nlp_features.csv"
    output_file = "data/processed/final_augmented_dataset.csv"
    
    merge_features(raw_tmdb, nlp_feats, output_file)
