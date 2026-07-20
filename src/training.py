import os
import pandas as pd
import numpy as np
import json
import logging
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error
from sentence_transformers import SentenceTransformer

# Setup folders and logs
os.makedirs("models", exist_ok=True)
os.makedirs("processed", exist_ok=True)
os.makedirs("logs", exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(os.path.join("logs", "training.log")),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

from src.preprocessing import preprocess_linkedin_jobs, preprocess_ds_salaries, generate_market_intelligence
from src.feature_engineering import prepare_salary_dataset, build_career_transition_model
from src.data_loader import load_csv_data

def train_salary_model(df_features):
    """Trains a RandomForestRegressor pipeline to predict annual salary and saves it."""
    logger.info("Training Salary Predictor Model...")
    
    # Drop rows without salary
    df_train = df_features.dropna(subset=['annual_salary']).copy()
    
    X = df_train[['experience_years', 'work_setting', 'company_size', 'title_category']]
    y = df_train['annual_salary']
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    from sklearn.impute import SimpleImputer
    
    # Preprocessor
    categorical_features = ['work_setting', 'title_category']
    numeric_features = ['experience_years', 'company_size']
    
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ]
    )
    
    # Pipeline
    # Using RandomForestRegressor as it allows estimating prediction confidence intervals
    # by examining individual trees' predictions
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1))
    ])
    
    # Train
    pipeline.fit(X_train, y_train)
    logger.info("Salary model trained successfully!")
    
    # Evaluate
    y_pred = pipeline.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = root_mean_squared_error(y_test, y_pred)
    
    metrics = {
        'R2_Score': float(r2),
        'MAE': float(mae),
        'RMSE': float(rmse)
    }
    
    logger.info(f"Salary Predictor Metrics: R2={r2:.3f}, MAE={mae:.1f}, RMSE={rmse:.1f}")
    
    # Save model and metrics
    joblib.dump(pipeline, os.path.join("models", "salary_predictor.joblib"))
    with open(os.path.join("logs", "salary_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=4)
        
    logger.info("Salary Predictor model saved to: models/salary_predictor.joblib")
    return pipeline, metrics

def train_career_model():
    """Builds and caches career transition probabilities from resume history."""
    logger.info("Training Career Trajectory model...")
    try:
        # Load resume data - load in chunks or first 60k rows to optimize memory
        # since resume_data.csv has 217k rows, 60k is highly representative and fast to parse
        logger.info("Reading resume dataset (60,000 rows)...")
        df_res = load_csv_data("resume_data.csv", nrows=60000)
        
        transition_probs = build_career_transition_model(df_res)
        
        out_path = os.path.join("models", "career_transitions.json")
        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump(transition_probs, f, indent=4)
            
        logger.info(f"Career transition probabilities saved to: {out_path}")
    except Exception as e:
        logger.error(f"Error training career model: {e}")
        # Save a minimal fallback
        fallback = {
            "Data Analyst": {"Data Scientist": 0.4, "Senior Data Analyst": 0.4, "Analytics Manager": 0.2},
            "Software Engineer": {"Senior Software Engineer": 0.7, "Product Manager": 0.15, "Tech Lead": 0.15},
            "Data Scientist": {"Senior Data Scientist": 0.6, "ML/AI Engineer": 0.2, "Lead Data Scientist": 0.2}
        }
        with open(os.path.join("models", "career_transitions.json"), 'w', encoding='utf-8') as f:
            json.dump(fallback, f, indent=4)

def precompute_job_embeddings(df_jobs):
    """Computes and caches Sentence Transformer embeddings for sampled jobs."""
    logger.info("Computing Sentence Embeddings for sampled jobs...")
    
    # Check if already computed to save resource execution time
    emb_path = os.path.join("models", "job_embeddings.npy")
    if os.path.exists(emb_path):
        try:
            existing = np.load(emb_path)
            if len(existing) == len(df_jobs):
                logger.info(f"Job embeddings already exist at {emb_path} with matching row count ({len(existing)}). Skipping re-computation.")
                return
        except Exception as e:
            logger.warning(f"Error loading existing job embeddings: {e}. Recomputing.")
            
    # Initialize the model
    model = SentenceTransformer("all-MiniLM-L6-v2")
    
    # Construct descriptive search documents for each job
    # We combine job title, required skills, and a brief summary of description
    docs = []
    for idx, row in df_jobs.iterrows():
        title = str(row['title'])
        skills = str(row['required_skills']).replace('|', ', ') if pd.notna(row['required_skills']) else 'None'
        desc_snippet = str(row['description'])[:500]
        doc = f"Title: {title} | Required Skills: {skills} | Description: {desc_snippet}"
        docs.append(doc)
        
    logger.info(f"Encoding {len(docs)} job postings. This may take a minute on CPU...")
    embeddings = model.encode(docs, show_progress_bar=True, batch_size=64)
    
    # Save embeddings
    emb_path = os.path.join("models", "job_embeddings.npy")
    np.save(emb_path, embeddings)
    logger.info(f"Job embeddings precomputed and saved to: {emb_path}")

def main():
    logger.info("="*50)
    logger.info("STARTING PIPELINE TRAINING")
    logger.info("="*50)
    
    # 1. Preprocess & cache raw datasets
    df_postings, df_jobs_sampled = preprocess_linkedin_jobs(max_jobs_to_cache=15000)
    df_ds = preprocess_ds_salaries()
    
    # 2. Cache market aggregates
    generate_market_intelligence(df_postings, df_ds)
    
    # 3. Train and save Salary Predictor
    df_sal_features = prepare_salary_dataset(df_postings, df_ds)
    train_salary_model(df_sal_features)
    
    # 4. Train Career Trajectory Model
    train_career_model()
    
    # 5. Precompute Job embeddings
    precompute_job_embeddings(df_jobs_sampled)
    
    # 6. Copy databases to processed for production runtime
    try:
        import shutil
        from src.data_loader import find_file_in_subdirs
        raw_skills_path = find_file_in_subdirs("skills_database.json")
        if raw_skills_path:
            shutil.copy(raw_skills_path, os.path.join("processed", "skills_database.json"))
            logger.info("Successfully cached skills_database.json to processed/")
        else:
            logger.warning("Could not find raw skills_database.json to copy.")
            
        raw_resumes_path = find_file_in_subdirs("test_resumes.json")
        if raw_resumes_path:
            shutil.copy(raw_resumes_path, os.path.join("processed", "test_resumes.json"))
            logger.info("Successfully cached test_resumes.json to processed/")
    except Exception as e:
        logger.error(f"Error copying database files to processed: {e}")
    
    logger.info("="*50)
    logger.info("PIPELINE TRAINING COMPLETE")
    logger.info("="*50)

if __name__ == "__main__":
    main()
