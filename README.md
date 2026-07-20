# AI Career Twin 🧠

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![Streamlit App](https://static.streamlit.io/badge-tailwind.svg)](https://share.streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

AI Career Twin is a production-grade Machine Learning + NLP SaaS career intelligence application. It creates a digital twin profile of a candidate from a resume upload (PDF/DOCX) and leverages LinkedIn postings and career history data to generate salary predictions, career trajectories, and detailed market matching.

This project is refactored following **production ML design principles**, completely separating the heavy **Offline Training Pipeline** from the lightweight **Online Prediction Pipeline**. The production deployment operates instantly, loaded from pre-compiled weights and pruned lookup tables, requiring **zero raw datasets at runtime**.

---

## 🛠 Decoupled Architecture

```mermaid
flowchart TD
    subgraph Offline Training Pipeline [Developer Workspace - Offline]
        A[(Raw Kaggle Datasets)] -->|Load Chunks| B[src/training.py]
        B -->|Feature Engineering| C[Random Forest Regressor]
        B -->|Sequence Transition Count| D[Markov Chain Model]
        B -->|Sentence Transformer| E[Jobs Embedding Generator]
        
        C -->|Serialize| F[models/salary_predictor.joblib]
        D -->|Serialize| G[models/career_transitions.json]
        E -->|Serialize| H[models/job_embeddings.npy]
        B -->|Prune Text & Save| I[processed/jobs_cleaned.csv]
        B -->|Copy Static JSON| J[processed/skills_database.json]
    end

    subgraph Online Prediction Pipeline [Production App - Live Deployed]
        F & G & H & I & J -->|Instant Load| K[src/prediction.py]
        L[Candidate PDF/DOCX] -->|Upload| M[Streamlit App]
        M -->|Inference Query| K
        K -->|Semantic Match| N[Top 20 Jobs & Explain AI]
        K -->|Quantile Forecasts| O[0, 2, 5 Year Salary Projections]
        K -->|Timeline Growth| P[Future Progression Roadmap]
        K -->|Programmatic PyMuPDF| Q[Downloadable PDF Report]
    end
```

---

## 🚀 Two-Phase Pipeline Execution

### 1. Training Pipeline (Offline Developer Phase)
- **Role**: Clean, engineer, train models, and precompute embeddings.
- **Input**: 500MB LinkedIn postings CSV, 217K historical resumes CSV, Data Science salaries CSV.
- **Output**: 
  - Trained RandomForest regressor pipeline saved in `models/salary_predictor.joblib` (handles NaNs and standardizes scales).
  - Precalculated Markov transition dictionary in `models/career_transitions.json`.
  - Sentence embeddings array in `models/job_embeddings.npy` (representing 15,000 top listings).
  - **Pruning Optimization**: Prunes the massive text description column from `processed/jobs_cleaned.csv` before writing to disk, compressing the database from 57MB to 7MB while keeping metadata (title, company, required skills) required to display job matches.
  - Caches `skills_database.json` and `test_resumes.json` inside the `processed/` directory.

### 2. Prediction Pipeline (Production App Phase)
- **Role**: Instantly starts and runs user inference.
- **Input**: User-uploaded resume file.
- **Assets Loaded**: Pre-trained model files and cached tables.
- **Properties**:
  - **Never Retrains**: The app starts in under 2 seconds since it doesn't parse or encode raw tables on startup.
  - **Zero Raw Data Required**: The raw `dataset` directory is fully gitignored and excluded from runtime execution.

---

## 📁 Repository Structure

```
.
├── processed/                   # Pruned runtime lookup assets (Git tracked)
│   ├── jobs_cleaned.csv         # 7MB sampled job metadata lookup (descriptions removed)
│   ├── skills_database.json     # Standardized skills taxonomy mapping
│   ├── test_resumes.json        # Test resume templates for validation
│   └── market_intelligence.json # Precomputed aggregates for dashboard graphs
├── models/                      # Trained model weights & precomputed arrays (Git tracked)
│   ├── salary_predictor.joblib  # Trained Random Forest Regressor pipeline
│   ├── career_transitions.json  # Precomputed Markov transition matrix
│   └── job_embeddings.npy       # Precomputed Sentence Transformer embeddings (23MB)
├── src/                         # Source modules
│   ├── data_loader.py           # Offline raw loader (fallback path mapping)
│   ├── preprocessing.py         # Offline clean & pruning script
│   ├── feature_engineering.py   # Experience mapping and transition pairs builder
│   ├── training.py              # Offline model training & caching coordinator
│   ├── prediction.py            # Online inference, matching, and PDF drawing
│   ├── evaluation.py            # Offline model scorer & feature importances
│   └── verify_pipeline.py       # Online-ready automated integration suite
├── frontend/                    # Streamlit interface
│   └── app.py                   # Custom CSS radial dark layout
├── reports/                     # Transient PDF report folder (Gitignored)
├── requirements.txt             # Project dependencies
├── .gitignore                   # Excludes raw datasets (500MB+), pycache, and logs
└── README.md                    # Professional README
```

---

## 💻 Running Locally

### 1. Training (Offline setup)
Place the raw Kaggle subfolders inside a `dataset/` directory in the root folder, then trigger the training suite to write all artifacts:
```bash
pip install -r requirements.txt
python -m src.training
```
*(The Sentence Transformer step checks `models/job_embeddings.npy` and will automatically bypass encoding if the array is already pre-compiled).*

### 2. Production Running
Once the weights are created under `models/` and `processed/`, the raw `dataset/` folder can be safely deleted or moved. Start Streamlit directly:
```bash
streamlit run frontend/app.py
```

### 3. Validation Tests
Verify that all ML pipelines run successfully in a decoupled context using the validation runner:
```bash
python -m src.verify_pipeline
```
This script will mock a candidate resume PDF, run it through the prediction pipeline, and output a styled PDF report in `reports/Career_Twin_Report_Alice_Johnson.pdf`.

---

## 🌐 Live Demo & Deployment
- **Deployment Platform**: Ready for immediate deployment to Streamlit Community Cloud, Heroku, or AWS Elastic Beanstalk.
- **Live Demo Link**: `[Insert Live Demo URL]`

## 📄 License
This project is licensed under the MIT License - see the LICENSE file for details.
