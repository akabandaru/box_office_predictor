import numpy as np
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor
import pandas as pd

def train_xgboost(data, target_col="revenue", target_is_log=True, tune=False):
    if target_col not in data.columns:
        raise ValueError(f"'{target_col}' is missing from the dataset.")

    X = data.select_dtypes(include=["number"]).drop(columns=[target_col], errors="ignore")
    y = pd.to_numeric(data[target_col], errors="coerce")

    if y.isna().any():
        raise ValueError(f"'{target_col}' has some null or non-numeric vals")
    if X.empty:
        raise ValueError("No numeric cols")


    if target_is_log:
        y = np.log1p(y)

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.25, random_state=42
    )

    if tune:
        print("tweaking hyperparameters")
        param_grid = {
            'learning_rate': [0.01, 0.02, 0.05, 0.1],
            'max_depth': [4, 6, 8],
            'subsample': [0.6, 0.8, 1.0],
            'colsample_bytree': [0.6, 0.8, 1.0]
        }
        base_model = XGBRegressor(n_estimators=500, random_state=42)
        search = RandomizedSearchCV(
            base_model, param_grid, n_iter=10, cv=3, 
            scoring='neg_mean_squared_error', random_state=42, n_jobs=-1
        )
        search.fit(X_train_val, y_train_val)
        model = search.best_estimator_
        print(f"Best params found: {search.best_params_}")
        
        y_pred = model.predict(X_test)
        train_pred = model.predict(X_train_val)

        y_train_target = y_train_val

    else:
        model = XGBRegressor(
            n_estimators=1000,
            learning_rate=0.02,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            early_stopping_rounds=50,
            random_state=42
        )
        
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            verbose=100
        )
        
        y_pred = model.predict(X_test)
        train_pred = model.predict(X_train)
        y_train_target = y_train

    if target_is_log:
        y_pred = np.clip(y_pred, a_min=None, a_max=25)
        y_pred_real = np.expm1(y_pred)
        y_test_real = np.expm1(y_test)
    else:
        y_pred_real = y_pred
        y_test_real = y_test
    
    metrics = {
        "RMSE_log": np.sqrt(mean_squared_error(y_test, y_pred)),
        "MAE_log": mean_absolute_error(y_test, y_pred),
        "Train R2_log": r2_score(y_train_target, train_pred),
        "Test R2_log": r2_score(y_test, y_pred),
        "RMSE_real": np.sqrt(mean_squared_error(y_test_real, y_pred_real)),
    }
    
    importance_df = pd.DataFrame({
        "feature": X.columns,
        "importance": model.feature_importances_
    }).sort_values("importance", ascending=False).head(20)
    
    return model, metrics, importance_df, y_test_real, y_pred_real
