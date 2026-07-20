import os
import json
import logging
import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)

def evaluate_salary_predictor():
    """Loads the trained Salary Predictor, runs evaluation on test data, and logs results."""
    logger.info("Evaluating Salary Predictor model...")
    
    # Load model
    model_path = os.path.join("models", "salary_predictor.joblib")
    if not os.path.exists(model_path):
        logger.error(f"Salary Predictor model not found at {model_path}.")
        return None
        
    pipeline = joblib.load(model_path)
    
    # Load clean features
    feats_path = os.path.join("processed", "salary_features_clean.csv")
    if not os.path.exists(feats_path):
        logger.error(f"Salary features clean file not found at {feats_path}.")
        return None
        
    df_features = pd.read_csv(feats_path)
    df_train = df_features.dropna(subset=['annual_salary']).copy()
    
    X = df_train[['experience_years', 'work_setting', 'company_size', 'title_category']]
    y = df_train['annual_salary']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    y_pred = pipeline.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = root_mean_squared_error(y_test, y_pred)
    
    # Extract Feature Importances from RandomForest inside pipeline
    preprocessor = pipeline.named_steps['preprocessor']
    regressor = pipeline.named_steps['regressor']
    
    # Get feature names after transformation
    # numeric features are untouched in scaler names
    num_features = ['experience_years', 'company_size']
    # categorical features are one-hot encoded
    cat_encoder = preprocessor.named_transformers_['cat']
    cat_features = list(cat_encoder.get_feature_names_out(['work_setting', 'title_category']))
    
    feature_names = num_features + cat_features
    importances = regressor.feature_importances_
    
    feature_importance_map = {}
    for name, imp in zip(feature_names, importances):
        feature_importance_map[name] = float(imp)
        
    # Sort feature importances
    sorted_importances = dict(sorted(feature_importance_map.items(), key=lambda x: x[1], reverse=True))
    
    eval_metrics = {
        'R2_Score': float(r2),
        'MAE': float(mae),
        'RMSE': float(rmse),
        'feature_importances': sorted_importances,
        'dataset_total_samples': len(df_train),
        'train_samples': len(X_train),
        'test_samples': len(X_test)
    }
    
    # Save evaluation report
    eval_report_path = os.path.join("processed", "evaluation_report.json")
    with open(eval_report_path, "w", encoding="utf-8") as f:
        json.dump(eval_metrics, f, indent=4)
        
    logger.info(f"Evaluation report written to {eval_report_path}")
    logger.info(f"Top features driving salary: {list(sorted_importances.keys())[:5]}")
    
    return eval_metrics

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    evaluate_salary_predictor()
