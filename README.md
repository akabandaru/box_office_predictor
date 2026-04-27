# Predicting Box Office Performance with Machine Learning

**Machine Learning Project - Machine Learning Project Proposal | the team**

## Team Members

- Nithyaa Bala
- Akanksh Bandaru
- Advait Sepuri
- Aryamann Sheoran
- Mengping Zhang

## Proposal Video

[Watch the proposal video](https://youtu.be/CFsefVV0Rzo)

## Files Description
- index.html: Project proposal / static landing page describing goals, methods, and team.
- README.md: Project proposal and team contributions (proposal-oriented, not a developer README).
- requirements.txt: Python dependencies used for the notebooks and scripts.
- notebooks/: Jupyter notebooks used for EDA and modeling. Key notebooks:
  - notebooks/01_data_exploration.ipynb — initial data exploration
  - notebooks/02_data_visualization.ipynb — plotting and visualization
  - notebooks/03_data_collection.ipynb — orchestrates API calls to YouTube and Wikipedia to collect external features
  - notebooks/04_nlp_sentiment.ipynb — runs VADER sentiment analysis on YouTube comments to generate a hype score
  - notebooks/kmeans.ipynb — clustering experiments
  - notebooks/pipeline.ipynb — data processing pipeline experiments
  - notebooks/xgboost_model.ipynb — modeling with XGBoost
- src/: reusable Python modules
  - src/tmdb_preprocessing.py — ingestion and feature engineering of the TMDB 10k dataset (one-hot encoding, cast/director features, log transforms)
  - src/youtube_api.py — connects to the YouTube Data API to extract trailer views, likes, and top comments for NLP sentiment analysis
  - src/trends_api.py — connects to the Wikimedia API to extract pre-release Wikipedia pageviews
  - src/nlp_preprocessing.py — implements VADER sentiment analysis to clean and score text data
  - src/kmeans_model.py — preprocessing helpers and KMeans utilities (finding best K, fitting, profiling clusters)
  - src/xgboost_model.py — training wrapper for XGBoost regression (splitting, fitting, producing metrics and feature importances)

## Local Setup

1. Download the [TMDB 10,000 dataset from Kaggle](https://www.kaggle.com/datasets/ashenp/tmdb-box-office-dataset-for-prediction) and place it at `data/raw/tmdb_10000_movies.csv`.
2. Create and activate a virtual environment.
3. Install dependencies from requirements.txt.
4. Create a `.env` file in the root directory and add your YouTube API key: `Youtube_API_KEY="your_key_here"`
5. To generate the dataset, run `notebooks/03_data_collection.ipynb` followed by `notebooks/04_nlp_sentiment.ipynb`.
6. Open the modeling notebooks in notebooks/ or import functions from src/ in your own scripts.

Example setup commands:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Minimal Usage Example

```python
from src.tmdb_preprocessing import clean_tmdb_data
from src.xgboost_model import train_xgboost

df = clean_tmdb_data("data/raw/tmdb_10000_movies.csv")
model, metrics, importance_df, y_test_real, y_pred_real = train_xgboost(df)
print(metrics)
```

## Contribution Table

| Name             | Proposal Contributions                                                                       |
| ---------------- | -------------------------------------------------------------------------------------------- |
| Nithyaa Bala     | Report - Introduction/Background, Problem Definition; Presentation - Introduction/Background |
| Akanksh Bandaru   | Report - Datasets, Gantt Chart; Presentation - Problem Definition, Results & Discussion      |
| Advait Sepuri    | Report - Methods (Data Preprocessing, ML Models); Contribution Table                         |
| Aryamann Sheoran | Report - Results & Discussion; Presentation - Results & Discussion; Video Editing            |
| Mengping Zhang   | Presentation - Methods (Data Preprocessing, ML Models); Github Repository Initialization     |
