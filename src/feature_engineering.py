import os
import pandas as pd
import numpy as np
import ast
import logging
from collections import defaultdict

logger = logging.getLogger(__name__)

def map_experience_years(exp_val):
    """Maps categorical experience descriptors or text to numeric years."""
    val_str = str(exp_val).lower().strip()
    
    # Check if it is a number
    try:
        return float(val_str)
    except ValueError:
        pass
    
    # Mappings for common linkedin / DS categories
    if 'entry' in val_str or 'en' == val_str or 'intern' in val_str:
        return 1.0
    elif 'associate' in val_str or 'junior' in val_str:
        return 3.0
    elif 'mid' in val_str or 'mi' == val_str:
        return 5.0
    elif 'senior' in val_str or 'se' == val_str:
        return 8.0
    elif 'director' in val_str:
        return 12.0
    elif 'executive' in val_str or 'ex' == val_str:
        return 15.0
    
    # Try parsing integers from text (e.g., "5 years", "3-5 years")
    import re
    nums = re.findall(r'\d+', val_str)
    if nums:
        # If range, return average
        return np.mean([float(n) for n in nums])
        
    return 5.0  # Default to 5 years (mid-level) if unspecified

def map_company_size(size):
    """Maps company sizes (S, M, L or numeric sizes 1-7) to a standard scale 1 to 3."""
    val_str = str(size).upper().strip()
    if val_str in ['S', '1', '2']:
        return 1.0 # Small
    elif val_str in ['M', '3', '4', '5']:
        return 2.0 # Medium
    elif val_str in ['L', '6', '7']:
        return 3.0 # Large
    return 2.0 # Default

def prepare_salary_dataset(df_postings, df_ds):
    """Constructs the feature matrix X and target y for salary predictor model."""
    logger.info("Preparing salary regression features...")
    
    # Extract records with valid annual salary from postings
    p_sal = df_postings[df_postings['annual_salary'].notna()].copy()
    p_feats = pd.DataFrame()
    p_feats['title'] = p_sal['title']
    p_feats['experience_years'] = p_sal['formatted_experience_level'].apply(map_experience_years)
    p_feats['work_setting'] = p_sal['work_setting'].fillna('Onsite')
    p_feats['company_size'] = p_sal['company_size'].apply(map_company_size)
    p_feats['annual_salary'] = p_sal['annual_salary']
    
    # Extract records from ds_salaries
    ds_feats = pd.DataFrame()
    ds_feats['title'] = df_ds['title']
    ds_feats['experience_years'] = df_ds['experience_level_name'].apply(map_experience_years)
    ds_feats['work_setting'] = df_ds['work_setting']
    ds_feats['company_size'] = df_ds['company_size'].apply(map_company_size)
    ds_feats['annual_salary'] = df_ds['annual_salary']
    
    # Concatenate features
    df_features = pd.concat([p_feats, ds_feats], ignore_index=True)
    
    # Standardize job title into categories
    def standardize_title(t):
        t = str(t).lower()
        if 'data scientist' in t or 'science' in t: return 'Data Scientist'
        if 'data engineer' in t: return 'Data Engineer'
        if 'machine learning' in t or 'ml' in t or 'ai' in t: return 'ML/AI Engineer'
        if 'software' in t and 'engineer' in t: return 'Software Engineer'
        if 'developer' in t: return 'Software Developer'
        if 'analyst' in t: return 'Data Analyst'
        if 'manager' in t: return 'Product/Project Manager'
        if 'director' in t or 'executive' in t or 'lead' in t: return 'Director/Lead'
        if 'consultant' in t: return 'Consultant'
        return 'Other Specialists'
        
    df_features['title_category'] = df_features['title'].apply(standardize_title)
    
    # Save a clean copy
    processed_dir = r"c:\New Linkedin project\processed"
    df_features.to_csv(os.path.join(processed_dir, "salary_features_clean.csv"), index=False)
    
    return df_features

def build_career_transition_model(df_resumes):
    """Parses resume positions sequence and builds a first-order Markov Chain model."""
    logger.info("Parsing resume positions and building Markov transition model...")
    
    # Transition dictionary: current_role -> next_role -> count
    transitions = defaultdict(lambda: defaultdict(int))
    # Role frequency dictionary
    role_counts = defaultdict(int)
    
    # Helper to normalize role names
    def normalize_role(role_name):
        r = str(role_name).strip().lower()
        if not r or r == 'n/a' or r == 'none':
            return None
        # Group similar titles to prevent sparseness
        if 'data scientist' in r or 'data science' in r: return 'Data Scientist'
        if 'data engineer' in r: return 'Data Engineer'
        if 'machine learning' in r or 'ml engineer' in r or 'ai engineer' in r: return 'ML/AI Engineer'
        if 'data analyst' in r: return 'Data Analyst'
        if 'business analyst' in r: return 'Business Analyst'
        if 'senior software engineer' in r or 'sr. software engineer' in r: return 'Senior Software Engineer'
        if 'software engineer' in r or 'software developer' in r: return 'Software Engineer'
        if 'web developer' in r or 'frontend developer' in r or 'backend developer' in r: return 'Software Engineer'
        if 'project manager' in r: return 'Project Manager'
        if 'product manager' in r: return 'Product Manager'
        if 'accountant' in r: return 'Accountant'
        if 'systems administrator' in r or 'sysadmin' in r: return 'Systems Administrator'
        if 'intern' in r: return 'Intern'
        
        # Capitalize and return short title
        return r.title()

    # Process each row
    for idx, row in df_resumes.iterrows():
        positions_str = row['positions']
        if pd.isna(positions_str):
            continue
            
        try:
            # Safely parse python list from string
            pos_list = ast.literal_eval(positions_str)
            if not isinstance(pos_list, list) or len(pos_list) < 2:
                continue
            
            # Since resumes are written newest experience first, reverse them to get chronological order
            chronological_roles = [normalize_role(r) for r in reversed(pos_list)]
            # Filter out None values
            chronological_roles = [r for r in chronological_roles if r is not None]
            
            for i in range(len(chronological_roles) - 1):
                curr = chronological_roles[i]
                nxt = chronological_roles[i+1]
                if curr != nxt:  # Transition only if roles differ
                    transitions[curr][nxt] += 1
                    role_counts[curr] += 1
                    
        except Exception:
            # Ignore parsing errors for individual rows
            continue
            
    # Calculate transition probabilities
    transition_probabilities = {}
    for curr, next_roles in transitions.items():
        total = sum(next_roles.values())
        if total > 0:
            probs = {}
            for nxt, count in next_roles.items():
                prob = count / total
                if prob >= 0.02:  # Keep only transitions with >= 2% probability
                    probs[nxt] = round(prob, 3)
            # Re-normalize if filtered
            new_total = sum(probs.values())
            if new_total > 0:
                probs = {nxt: round(p/new_total, 3) for nxt, p in probs.items()}
                transition_probabilities[curr] = probs
                
    logger.info(f"Transition model built with {len(transition_probabilities)} unique starting roles.")
    return transition_probabilities
