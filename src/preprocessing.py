import os
import pandas as pd
import numpy as np
import json
import logging
from src.data_loader import load_csv_data, load_json_data

logger = logging.getLogger(__name__)

def clean_salary(df):
    """Normalizes salary data to an annual USD rate."""
    # Ensure standard columns are present
    min_col = 'min_salary'
    max_col = 'max_salary'
    med_col = 'med_salary'
    period_col = 'pay_period'
    
    # Fill in from normalized_salary if present
    if 'normalized_salary' in df.columns:
        df['annual_salary'] = df['normalized_salary']
    else:
        df['annual_salary'] = np.nan

    # Custom calculation fallback
    def calc_annual(row):
        if pd.notna(row['annual_salary']):
            return row['annual_salary']
        
        # Get base value
        val = np.nan
        if pd.notna(row[med_col]):
            val = row[med_col]
        elif pd.notna(row[min_col]) and pd.notna(row[max_col]):
            val = (row[min_col] + row[max_col]) / 2.0
        elif pd.notna(row[min_col]):
            val = row[min_col]
        elif pd.notna(row[max_col]):
            val = row[max_col]
        
        if pd.isna(val):
            return np.nan
        
        # Scale based on period
        period = str(row[period_col]).upper() if pd.notna(row[period_col]) else 'YEARLY'
        if 'HOUR' in period:
            return val * 2080  # 40 hrs/wk * 52 wks
        elif 'WEEK' in period:
            return val * 52
        elif 'MONTH' in period:
            return val * 12
        elif 'ONCE' in period or 'BIWEEK' in period:
            return val * 26
        else:
            return val

    df['annual_salary'] = df.apply(calc_annual, axis=1)
    
    # Filter reasonable salaries (e.g., between 10k and 1m USD)
    df.loc[(df['annual_salary'] < 10000) | (df['annual_salary'] > 1000000), 'annual_salary'] = np.nan
    return df

def clean_location(df):
    """Standardizes locations to city, state, country."""
    if 'location' in df.columns:
        df['cleaned_location'] = df['location'].fillna('United States')
        # Split on comma to guess state
        def get_state_country(loc):
            parts = [p.strip() for p in str(loc).split(',')]
            if len(parts) >= 2:
                return parts[-1]
            return 'US'
        df['state_country'] = df['cleaned_location'].apply(get_state_country)
    else:
        df['cleaned_location'] = 'United States'
        df['state_country'] = 'US'
    return df

def preprocess_linkedin_jobs(max_jobs_to_cache=15000):
    """Preprocesses large LinkedIn jobs dataset and samples it for the web application."""
    logger.info("Starting LinkedIn Job Postings preprocessing...")
    
    # 1. Load job postings
    df_postings = load_csv_data("postings.csv")
    
    # Load companies data to merge company_size
    try:
        df_companies = load_csv_data("companies.csv")
        df_companies_subset = df_companies[['company_id', 'company_size']].drop_duplicates()
        df_postings = pd.merge(df_postings, df_companies_subset, on='company_id', how='left')
        logger.info("Successfully merged company_size from companies.csv")
    except Exception as e:
        logger.warning(f"Could not merge company details: {e}")
        df_postings['company_size'] = np.nan
    
    # Clean salary and locations
    df_postings = clean_salary(df_postings)
    df_postings = clean_location(df_postings)
    
    # 2. Load and join job skills mapping
    try:
        df_job_skills = load_csv_data("job_skills.csv")
        df_skills_map = load_csv_data("skills.csv")
        
        # Merge skills to get skill names
        df_skills_joined = pd.merge(df_job_skills, df_skills_map, on='skill_abr', how='inner')
        
        # Group skills by job_id
        job_skills_agg = df_skills_joined.groupby('job_id')['skill_name'].apply(lambda x: '|'.join(set(x))).reset_index()
        job_skills_agg.rename(columns={'skill_name': 'required_skills'}, inplace=True)
        
        # Merge back to postings
        df_postings = pd.merge(df_postings, job_skills_agg, on='job_id', how='left')
    except Exception as e:
        logger.warning(f"Could not merge job skills: {e}. Using fallback skills extraction.")
        df_postings['required_skills'] = ""

    # Ensure required_skills is text
    df_postings['required_skills'] = df_postings['required_skills'].fillna("")
    
    # Standardize job title and description
    df_postings['title'] = df_postings['title'].fillna("Unknown Role")
    df_postings['description'] = df_postings['description'].fillna("")
    
    # Filter postings with descriptions (essential for NLP job matching)
    df_postings = df_postings[df_postings['description'].str.len() > 10].reset_index(drop=True)
    
    # Standardize work type and remote
    df_postings['formatted_work_type'] = df_postings['formatted_work_type'].fillna("Full-time")
    df_postings['work_setting'] = 'Onsite'
    if 'remote_allowed' in df_postings.columns:
        df_postings.loc[df_postings['remote_allowed'] == 1, 'work_setting'] = 'Remote'
    # Fallback checking text
    df_postings.loc[df_postings['description'].str.contains('hybrid', case=False, na=False), 'work_setting'] = 'Hybrid'
    
    # 3. Stratified sampling to create a lightweight jobs dataset
    # We prioritize tech/data jobs and postings with valid salary info
    tech_keywords = ['software', 'developer', 'engineer', 'data', 'analyst', 'manager', 'product', 'designer', 'consultant', 'science']
    pattern = '|'.join(tech_keywords)
    
    df_postings['is_tech'] = df_postings['title'].str.contains(pattern, case=False, na=False).astype(int)
    df_postings['has_salary'] = df_postings['annual_salary'].notna().astype(int)
    
    # Sort: Tech jobs with salary first, then tech jobs without, then others with salary
    df_postings['sort_score'] = df_postings['is_tech'] * 3 + df_postings['has_salary'] * 2
    df_postings = df_postings.sort_values(by='sort_score', ascending=False).reset_index(drop=True)
    
    # Keep top N postings for performance
    df_sampled = df_postings.head(max_jobs_to_cache).copy()
    
    # Save the processed sampled job database (pruning description to optimize space for git/production)
    processed_dir = r"c:\New Linkedin project\processed"
    os.makedirs(processed_dir, exist_ok=True)
    
    jobs_out_path = os.path.join(processed_dir, "jobs_cleaned.csv")
    cols_to_keep = [col for col in df_sampled.columns if col != 'description']
    df_sampled[cols_to_keep].to_csv(jobs_out_path, index=False)
    logger.info(f"Saved cleaned and sampled jobs ({len(df_sampled)} rows, pruned description) to: {jobs_out_path}")
    
    return df_postings, df_sampled

def preprocess_ds_salaries():
    """Cleans and standardizes the Data Science salaries dataset."""
    logger.info("Preprocessing Data Science Salaries...")
    df_ds = load_csv_data("ds_salaries.csv")
    
    # Map experience level
    exp_mapping = {
        'EN': 'Entry-level',
        'MI': 'Mid-level',
        'SE': 'Senior-level',
        'EX': 'Executive-level'
    }
    df_ds['experience_level_name'] = df_ds['experience_level'].map(exp_mapping).fillna('Mid-level')
    
    # Standardize columns for merge
    df_ds['annual_salary'] = df_ds['salary_in_usd']
    df_ds['title'] = df_ds['job_title']
    df_ds['work_setting'] = df_ds['remote_ratio'].map({0: 'Onsite', 50: 'Hybrid', 100: 'Remote'}).fillna('Remote')
    df_ds['formatted_work_type'] = df_ds['employment_type'].map({'FT': 'Full-time', 'PT': 'Part-time', 'CT': 'Contract', 'FL': 'Freelance'}).fillna('Full-time')
    
    return df_ds

def generate_market_intelligence(df_postings, df_ds):
    """Precomputes and caches aggregated market metrics for fast UI load times."""
    logger.info("Generating and caching Market Intelligence...")
    
    # 1. Salary distributions (overall & tech)
    # Combine normalized salaries from both postings and ds_salaries
    salaries_postings = df_postings[df_postings['annual_salary'].notna()]['annual_salary'].tolist()
    salaries_ds = df_ds['annual_salary'].tolist()
    all_salaries = salaries_postings + salaries_ds
    
    # Build histogram bins
    hist, bin_edges = np.histogram(all_salaries, bins=20)
    salary_distribution = {
        'counts': hist.tolist(),
        'bins': [float(b) for b in bin_edges]
    }
    
    # 2. Top paying roles
    # Combine roles and group
    df_comb_sal = pd.concat([
        df_postings[df_postings['annual_salary'].notna()][['title', 'annual_salary']],
        df_ds[['title', 'annual_salary']]
    ], ignore_index=True)
    
    # Standardize title names a bit
    def normalize_title_group(t):
        t = str(t).lower()
        if 'data scientist' in t or 'science' in t: return 'Data Scientist'
        if 'data engineer' in t: return 'Data Engineer'
        if 'machine learning' in t or 'ml' in t or 'ai' in t: return 'ML/AI Engineer'
        if 'software' in t and 'engineer' in t: return 'Software Engineer'
        if 'developer' in t: return 'Software Developer'
        if 'analyst' in t: return 'Data Analyst'
        if 'manager' in t: return 'Product/Project Manager'
        if 'director' in t or 'executive' in t or 'lead' in t: return 'Director/Lead'
        return 'Other Specialists'
        
    df_comb_sal['role_category'] = df_comb_sal['title'].apply(normalize_title_group)
    top_paying_roles = df_comb_sal.groupby('role_category')['annual_salary'].mean().sort_values(ascending=False).to_dict()
    
    # 3. Top hiring companies
    top_hiring_companies = df_postings['company_name'].value_counts().head(20).to_dict()
    
    # 4. Remote vs Hybrid vs Onsite distributions
    work_setting_counts = df_postings['work_setting'].value_counts().to_dict()
    
    # 5. Top demanded skills
    all_skills = []
    for skill_str in df_postings['required_skills'].dropna():
        if skill_str:
            all_skills.extend([s.strip() for s in skill_str.split('|') if s.strip()])
    
    skills_series = pd.Series(all_skills)
    top_demanded_skills = skills_series.value_counts().head(30).to_dict()
    
    # 6. Experience distributions
    exp_col = 'formatted_experience_level' if 'formatted_experience_level' in df_postings.columns else 'experience_level'
    if exp_col in df_postings.columns:
        exp_dist = df_postings[exp_col].fillna('Not Specified').value_counts().to_dict()
    else:
        exp_dist = {'Not Specified': len(df_postings)}

    # Compile the intelligence cache
    market_intelligence = {
        'salary_distribution': salary_distribution,
        'top_paying_roles': top_paying_roles,
        'top_hiring_companies': top_hiring_companies,
        'work_setting_counts': work_setting_counts,
        'top_demanded_skills': top_demanded_skills,
        'experience_distribution': exp_dist,
        'average_salary_usd': float(np.mean(all_salaries)) if all_salaries else 0.0,
        'median_salary_usd': float(np.median(all_salaries)) if all_salaries else 0.0
    }
    
    # Save cache
    processed_dir = r"c:\New Linkedin project\processed"
    os.makedirs(processed_dir, exist_ok=True)
    out_path = os.path.join(processed_dir, "market_intelligence.json")
    
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(market_intelligence, f, indent=4)
        
    logger.info(f"Market Intelligence saved successfully to: {out_path}")
    return market_intelligence

if __name__ == "__main__":
    df_postings, df_sampled = preprocess_linkedin_jobs()
    df_ds = preprocess_ds_salaries()
    generate_market_intelligence(df_postings, df_ds)
