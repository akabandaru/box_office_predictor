import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor
import pandas as pd

def train_xgboost(data, target_col="revenue", target_is_log=True):
    if target_col not in data.columns:
        raise ValueError(f"Target column '{target_col}' is missing from the input DataFrame.")

    X = data.select_dtypes(include=["number"]).drop(columns=[target_col], errors="ignore")
    y = pd.to_numeric(data[target_col], errors="coerce")

    if y.isna().any():
        raise ValueError(f"Target column '{target_col}' contains non-numeric or null values.")
    if X.empty:
        raise ValueError("No numeric feature columns available for training.")

    # 1. Split into 80% Train/Val and 20% Test
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 2. Split the 80% into 75% Train and 25% Val 
    # (0.8 * 0.25 = 0.2 of the original data)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.25, random_state=42
    )

    # Define model
    model = XGBRegressor(
    n_estimators=1000,
    learning_rate=0.02,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    early_stopping_rounds=50,
    random_state=42
    )
    
    # Fit
    model.fit(
    X_train,
    y_train,
    eval_set=[(X_val, y_val)],
    verbose=100
    )
    
    # Predict
    y_pred = model.predict(X_test)
    train_pred = model.predict(X_train)

    if target_is_log:
        y_pred_real = np.expm1(y_pred)
        y_test_real = np.expm1(y_test)
    else:
        y_pred_real = y_pred
        y_test_real = y_test
    
    # Metrics
    metrics = {
        "RMSE_log": np.sqrt(mean_squared_error(y_test, y_pred)),
        "MAE_log": mean_absolute_error(y_test, y_pred),
        "Train R2_log": r2_score(y_train, train_pred),
        "Test R2_log": r2_score(y_test, y_pred),
        "RMSE_real": np.sqrt(mean_squared_error(y_test_real, y_pred_real)),
    }
    
    # Visual feature importance
    importance_df = pd.DataFrame({
        "feature": X.columns,
        "importance": model.feature_importances_
    }).sort_values("importance", ascending=False).head(20)
    
    return model, metrics, importance_df, y_test_real, y_pred_real
