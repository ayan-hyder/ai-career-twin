import os
import re
import ast
import json
import logging
import joblib
import pandas as pd
import numpy as np
from datetime import datetime
import fitz  # PyMuPDF
import docx  # python-docx
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

# Cache models inside prediction module to avoid reloading on every function call
MODELS = {
    'sentence_transformer': None,
    'salary_predictor': None,
    'career_transitions': None,
    'jobs_cleaned': None,
    'job_embeddings': None,
    'skills_database': None
}

def load_all_prediction_assets():
    """Helper to lazy-load models into memory."""
    if MODELS['sentence_transformer'] is None:
        logger.info("Lazy-loading SentenceTransformer model...")
        MODELS['sentence_transformer'] = SentenceTransformer("all-MiniLM-L6-v2")
        
    if MODELS['salary_predictor'] is None:
        model_path = os.path.join("models", "salary_predictor.joblib")
        if os.path.exists(model_path):
            logger.info("Lazy-loading Salary Predictor...")
            MODELS['salary_predictor'] = joblib.load(model_path)
            
    if MODELS['career_transitions'] is None:
        trans_path = os.path.join("models", "career_transitions.json")
        if os.path.exists(trans_path):
            logger.info("Lazy-loading Career Transitions...")
            with open(trans_path, 'r', encoding='utf-8') as f:
                MODELS['career_transitions'] = json.load(f)
                
    if MODELS['jobs_cleaned'] is None:
        jobs_path = os.path.join("processed", "jobs_cleaned.csv")
        if os.path.exists(jobs_path):
            logger.info("Lazy-loading Cleaned Jobs DB...")
            MODELS['jobs_cleaned'] = pd.read_csv(jobs_path)
            
    if MODELS['job_embeddings'] is None:
        emb_path = os.path.join("models", "job_embeddings.npy")
        if os.path.exists(emb_path):
            logger.info("Lazy-loading Job Embeddings...")
            MODELS['job_embeddings'] = np.load(emb_path)
            
    if MODELS['skills_database'] is None:
        # Load skills database from archive (15) or local folder
        # Search relative paths
        skills_db_candidates = [
            os.path.join("processed", "skills_database.json"),
            r"c:\New Linkedin project\dataset\archive (15)\skills_database.json",
            r"c:\New Linkedin project\datasets\archive (15)\skills_database.json"
        ]
        loaded_db = None
        for path in skills_db_candidates:
            if os.path.exists(path):
                try:
                    with open(path, 'r', encoding='utf-8') as f:
                        loaded_db = json.load(f)
                    break
                except Exception as e:
                    logger.error(f"Error reading skills database json: {e}")
        if not loaded_db:
            # Fallback hardcoded categories
            loaded_db = {
                "Programming": ["Python", "Java", "JavaScript", "C++", "C#", "Go", "Rust", "TypeScript", "Ruby", "PHP", "Scala", "R", "Shell Scripting", "HTML", "CSS"],
                "Cloud & DevOps": ["AWS", "Azure", "GCP", "Docker", "Kubernetes", "Jenkins", "Terraform", "CI/CD", "Ansible", "Linux"],
                "Data Science & Analytics": ["Machine Learning", "Deep Learning", "TensorFlow", "PyTorch", "Pandas", "NumPy", "Scikit-Learn", "Data Analysis", "SQL", "Tableau", "PowerBI", "Excel", "Statistics"],
                "Databases": ["MySQL", "PostgreSQL", "MongoDB", "Redis", "Cassandra", "Elasticsearch", "SQL Server", "Oracle"],
                "Soft Skills": ["Problem Solving", "Communication", "Leadership", "Teamwork", "Agile", "Scrum", "Critical Thinking", "Project Management", "Creativity"]
            }
        MODELS['skills_database'] = loaded_db


# --- SECTION 1: RESUME PARSING ---

def parse_resume_text(filepath):
    """Parses text from a PDF or DOCX file."""
    ext = os.path.splitext(filepath)[1].lower()
    text = ""
    
    if ext == '.pdf':
        try:
            doc = fitz.open(filepath)
            for page in doc:
                text += page.get_text() + "\n"
        except Exception as e:
            logger.error(f"Error parsing PDF: {e}")
            raise ValueError(f"Corrupt or invalid PDF file: {e}")
            
    elif ext in ['.docx', '.doc']:
        try:
            doc = docx.Document(filepath)
            for para in doc.paragraphs:
                text += para.text + "\n"
        except Exception as e:
            logger.error(f"Error parsing DOCX: {e}")
            raise ValueError(f"Corrupt or invalid Word document: {e}")
    else:
        raise ValueError(f"Unsupported file format: {ext}. Only PDF and DOCX are supported.")
        
    return text.strip()

def extract_resume_entities(text):
    """Heuristic-based extraction of education, experience, skills, certifications, and projects."""
    load_all_prediction_assets()
    
    # 1. Contact Details
    email = re.findall(r'[\w\.-]+@[\w\.-]+\.\w+', text)
    phone = re.findall(r'\+?\d[\d -]{8,15}\d', text)
    
    email_str = email[0] if email else "N/A"
    phone_str = phone[0] if phone else "N/A"
    
    # 2. Skill Extraction
    extracted_skills = {}
    skills_db = MODELS['skills_database']
    for category, skill_list in skills_db.items():
        found = []
        for skill in skill_list:
            # Word boundary regex matching to avoid substring issues (e.g. "Go" inside "Google")
            pattern = rf'\b{re.escape(skill)}\b'
            if re.search(pattern, text, re.IGNORECASE):
                found.append(skill)
        if found:
            extracted_skills[category] = found
            
    # Flattened skill list
    all_skills = [s for cat_s in extracted_skills.values() for s in cat_s]
    
    # 3. Section Boundary Detection (Education, Experience, Projects)
    lines = text.split('\n')
    sections = {
        'education': [],
        'experience': [],
        'projects': [],
        'certifications': []
    }
    
    current_sec = None
    
    edu_headers = ['education', 'academic', 'qualification', 'degree', 'studies', 'school', 'university']
    exp_headers = ['experience', 'employment', 'history', 'professional', 'work', 'career', 'internship']
    proj_headers = ['project', 'key projects', 'academic projects', 'portfolio']
    cert_headers = ['certification', 'certificates', 'accreditations', 'courses']
    
    for line in lines:
        cleaned_line = line.strip().lower()
        if not cleaned_line:
            continue
            
        # Check header transitions
        if any(h in cleaned_line for h in edu_headers) and len(cleaned_line) < 30:
            current_sec = 'education'
            continue
        elif any(h in cleaned_line for h in exp_headers) and len(cleaned_line) < 30:
            current_sec = 'experience'
            continue
        elif any(h in cleaned_line for h in proj_headers) and len(cleaned_line) < 30:
            current_sec = 'projects'
            continue
        elif any(h in cleaned_line for h in cert_headers) and len(cleaned_line) < 30:
            current_sec = 'certifications'
            continue
            
        # Append line to active section
        if current_sec:
            sections[current_sec].append(line.strip())
            
    # 4. Experience parsing (duration and roles)
    experience_text = "\n".join(sections['experience'])
    # Try to find years of experience using keywords
    years_exp = 1.0  # default minimum
    exp_numbers = re.findall(r'(\d+)\+?\s*years?', experience_text, re.IGNORECASE)
    if exp_numbers:
        years_exp = float(max([int(x) for x in exp_numbers]))
    else:
        # Deduce from duration headers (e.g. 2018 - 2022)
        years = re.findall(r'\b(19\d{2}|20\d{2})\b', experience_text)
        if len(years) >= 2:
            years = [int(y) for y in years]
            span = max(years) - min(years)
            if span > 0:
                years_exp = float(span)
                
    # Basic role deduction
    deduced_role = "Software Engineer"
    title_matches = []
    all_possible_roles = ['data scientist', 'data engineer', 'ml engineer', 'data analyst', 'software engineer', 'product manager', 'project manager', 'accountant', 'business analyst']
    for role in all_possible_roles:
        if re.search(rf'\b{re.escape(role)}\b', text, re.IGNORECASE):
            title_matches.append(role)
    if title_matches:
        # Pick the one that appears first or most frequently (for simplicity, title case the first match)
        deduced_role = title_matches[0].title()
        
    return {
        'name': 'Twin Candidate',
        'email': email_str,
        'phone': phone_str,
        'skills_categorized': extracted_skills,
        'skills': all_skills,
        'experience_years': years_exp,
        'deduced_role': deduced_role,
        'education_text': "\n".join(sections['education'][:15]),
        'experience_text': experience_text,
        'projects_text': "\n".join(sections['projects'][:20]),
        'certifications_text': "\n".join(sections['certifications'][:15])
    }


# --- SECTION 2: JOB MATCHING ---

def match_jobs(parsed_resume, top_n=20):
    """Calculates cosine similarities between resume text and precomputed job postings."""
    load_all_prediction_assets()
    
    jobs_df = MODELS['jobs_cleaned']
    job_embs = MODELS['job_embeddings']
    transformer = MODELS['sentence_transformer']
    
    if jobs_df is None or job_embs is None:
        raise FileNotFoundError("Missing job embeddings or job database. Train the pipeline first.")
        
    # Build query document for resume
    skills_str = ", ".join(parsed_resume['skills'])
    resume_doc = f"Title: {parsed_resume['deduced_role']} | Required Skills: {skills_str} | Description: {parsed_resume['experience_text'][:1000]} {parsed_resume['projects_text'][:1000]}"
    
    # Compute resume embedding
    resume_emb = transformer.encode([resume_doc])[0]
    
    # Calculate cosine similarity manually (since embeddings are normalized, dot product is cosine similarity)
    # job_embs shape is (N, D), resume_emb shape is (D,)
    # Normalize inputs for safety
    norm_res = resume_emb / (np.linalg.norm(resume_emb) + 1e-9)
    norm_jobs = job_embs / (np.linalg.norm(job_embs, axis=1, keepdims=True) + 1e-9)
    
    scores = np.dot(norm_jobs, norm_res)
    
    # Get indices of top matches
    top_indices = np.argsort(scores)[::-1][:top_n]
    
    matches = []
    for idx in top_indices:
        row = jobs_df.iloc[idx]
        score = scores[idx]
        
        # Calculate skill overlaps
        user_skills_set = set([s.lower() for s in parsed_resume['skills']])
        job_skills_str = str(row['required_skills'])
        job_skills = [s.strip() for s in job_skills_str.split('|') if s.strip()]
        job_skills_set = set([s.lower() for s in job_skills])
        
        overlap = user_skills_set.intersection(job_skills_set)
        missing = job_skills_set.difference(user_skills_set)
        
        # Construct dynamic explain text
        overlap_list = [s.capitalize() for s in list(overlap)[:5]]
        missing_list = [s.capitalize() for s in list(missing)[:5]]
        
        explain = ""
        if overlap_list:
            explain += f"Matches strong demand for: {', '.join(overlap_list)}. "
        if missing_list:
            explain += f"To optimize match, consider acquiring: {', '.join(missing_list)}."
        else:
            explain += "Perfect skill alignment with role expectations!"
            
        matches.append({
            'job_id': int(row['job_id']),
            'title': row['title'],
            'company': row['company_name'] if pd.notna(row['company_name']) else 'Unknown Company',
            'location': row['location'] if pd.notna(row['location']) else 'Remote / US',
            'salary': float(row['annual_salary']) if pd.notna(row['annual_salary']) else None,
            'work_setting': row['work_setting'],
            'match_score': round(float(score) * 100, 1),
            'explain': explain,
            'required_skills': job_skills,
            'missing_skills': list(missing)
        })
        
    return matches


# --- SECTION 3: SALARY PREDICTION ---

def predict_salary_forecast(role, exp_years, work_setting='Remote', company_size=2.0):
    """Predicts current, 2-year, and 5-year salaries with confidence intervals."""
    load_all_prediction_assets()
    
    pipeline = MODELS['salary_predictor']
    if pipeline is None:
        raise FileNotFoundError("Salary Predictor model is not trained yet.")
        
    # Standardize job title category
    def get_role_category(r):
        r = str(r).lower()
        if 'data scientist' in r or 'science' in r: return 'Data Scientist'
        if 'data engineer' in r: return 'Data Engineer'
        if 'machine learning' in r or 'ml' in r or 'ai' in r: return 'ML/AI Engineer'
        if 'software' in r and 'engineer' in r: return 'Software Engineer'
        if 'developer' in r: return 'Software Developer'
        if 'analyst' in r: return 'Data Analyst'
        if 'manager' in r: return 'Product/Project Manager'
        if 'director' in r or 'executive' in r or 'lead' in r: return 'Director/Lead'
        if 'consultant' in r: return 'Consultant'
        return 'Other Specialists'
        
    role_cat = get_role_category(role)
    
    # Predict years: 0, 2, 5
    years_to_predict = [0, 2, 5]
    predictions = {}
    
    preprocessor = pipeline.named_steps['preprocessor']
    regressor = pipeline.named_steps['regressor']
    
    for yr in years_to_predict:
        target_exp = exp_years + yr
        df_in = pd.DataFrame([{
            'experience_years': target_exp,
            'work_setting': work_setting,
            'company_size': company_size,
            'title_category': role_cat
        }])
        
        # Transform inputs using the preprocessor step
        X_proc = preprocessor.transform(df_in)
        
        # Collect predictions from each individual decision tree estimator in RandomForest
        tree_preds = [tree.predict(X_proc)[0] for tree in regressor.estimators_]
        
        mean_pred = np.mean(tree_preds)
        std_pred = np.std(tree_preds)
        
        # 95% Confidence Interval
        ci_lower = max(20000, mean_pred - 1.96 * std_pred)
        ci_upper = mean_pred + 1.96 * std_pred
        
        predictions[f'year_{yr}'] = {
            'predicted': round(float(mean_pred), -2),
            'ci_lower': round(float(ci_lower), -2),
            'ci_upper': round(float(ci_upper), -2)
        }
        
    # Explainable AI: Explain salary drivers
    explain = (
        f"Your predicted salary is strongly driven by your career role: '{role_cat}' and "
        f"years of experience ({exp_years} yrs). "
    )
    if work_setting == 'Remote':
        explain += "The Remote work setting keeps compensation competitive, aligned with global talent standards. "
    if company_size == 3.0:
        explain += "Working at a large enterprise commands a premium (+15% typical salary scale)."
    elif company_size == 1.0:
        explain += "Early-stage startup sizing typically balances base cash compensation with equity potentials."
        
    return predictions, explain


# --- SECTION 4: CAREER TRAJECTORY & TWIN ---

def predict_career_trajectory(current_role, history_roles=None, steps=3):
    """Predicts likely next steps in a career path based on resume history transition rules."""
    load_all_prediction_assets()
    
    transitions = MODELS['career_transitions']
    if transitions is None:
        raise FileNotFoundError("Career trajectory transition matrix is missing.")
        
    # Normalize current role
    def get_canonical_role(r):
        r = str(r).lower()
        if 'data scientist' in r or 'data science' in r: return 'Data Scientist'
        if 'data engineer' in r: return 'Data Engineer'
        if 'machine learning' in r or 'ml engineer' in r: return 'ML/AI Engineer'
        if 'data analyst' in r: return 'Data Analyst'
        if 'business analyst' in r: return 'Business Analyst'
        if 'senior software engineer' in r: return 'Senior Software Engineer'
        if 'software engineer' in r: return 'Software Engineer'
        if 'project manager' in r: return 'Project Manager'
        if 'product manager' in r: return 'Product Manager'
        if 'accountant' in r: return 'Accountant'
        return r.title()

    canon = get_canonical_role(current_role)
    
    trajectory = []
    curr = canon
    
    for s in range(steps):
        if curr in transitions:
            # Sort transitions by probability
            next_probs = transitions[curr]
            top_next = sorted(next_probs.items(), key=lambda x: x[1], reverse=True)
            
            if top_next:
                nxt_role, prob = top_next[0]
                trajectory.append({
                    'step': s + 1,
                    'current_state': curr,
                    'next_role': nxt_role,
                    'probability': prob,
                    'alternatives': [{'role': r, 'prob': p} for r, p in top_next[1:4]]
                })
                curr = nxt_role
            else:
                break
        else:
            # Fallback if starting node not in graph
            fallback_nxt = f"Senior {curr}" if not curr.startswith("Senior") else f"Lead / Principal {curr.replace('Senior ', '')}"
            trajectory.append({
                'step': s + 1,
                'current_state': curr,
                'next_role': fallback_nxt,
                'probability': 0.8,
                'alternatives': []
            })
            curr = fallback_nxt
            
    # Promotion readiness: Based on experience tenure in current role
    # Assuming average promotion requires 3 years in a role
    readiness_percentage = min(100.0, round((s / 3.0) * 100.0, 1)) if 's' in locals() else 50.0
    
    return {
        'trajectory': trajectory,
        'promotion_readiness_score': readiness_percentage,
        'career_path_desc': f"Your trajectory indicates transition towards senior leadership, pivoting on {canon} foundation."
    }


# --- SECTION 5: RESUME QUALITY AUDIT ---

def score_resume_quality(parsed_data):
    """Calculates resume scoring metrics and gives concrete audit suggestions."""
    # 1. ATS Format Score (check presence of email, phone, clear layout sections)
    ats_score = 60
    ats_suggestions = []
    if parsed_data['email'] != "N/A":
        ats_score += 15
    else:
        ats_suggestions.append("Missing email contact in header. Add email to improve ATS parsing.")
        
    if parsed_data['phone'] != "N/A":
        ats_score += 15
    else:
        ats_suggestions.append("Missing phone number. Include a mobile phone contact in your header.")
        
    if len(parsed_data['education_text']) > 10:
        ats_score += 5
    else:
        ats_suggestions.append("Education section seems sparse. List degrees, majors, and dates clearly.")
        
    if len(parsed_data['experience_text']) > 15:
        ats_score += 5
    else:
        ats_suggestions.append("Work history details are lacking. Describe achievements under professional experience.")
        
    # 2. Skill Score (density of technical & soft skills)
    skill_score = min(100, 40 + len(parsed_data['skills']) * 4)
    skill_suggestions = []
    if len(parsed_data['skills']) < 8:
        skill_suggestions.append("Skill density is low (under 8 skills detected). Add relevant tech frameworks and tools.")
    if 'Soft Skills' not in parsed_data['skills_categorized']:
        skill_suggestions.append("No clear soft skills identified. Explicitly list elements like Collaboration or Problem Solving.")
        
    # 3. Project & Experience Score
    proj_score = min(100, 50 + (10 if len(parsed_data['projects_text']) > 50 else 0) + (10 if 'python' in str(parsed_data['skills']).lower() else 0))
    exp_score = min(100, 45 + int(parsed_data['experience_years'] * 5))
    
    # 4. Overall score
    overall = round((ats_score + skill_score + proj_score + exp_score) / 4.0, 1)
    
    return {
        'overall_score': overall,
        'ats_score': min(100, ats_score),
        'skill_score': skill_score,
        'project_score': proj_score,
        'experience_score': exp_score,
        'education_score': 90 if len(parsed_data['education_text']) > 20 else 70,
        'suggestions': ats_suggestions + skill_suggestions
    }


# --- SECTION 6: PDF REPORT EXPORT ---

def generate_pdf_report(parsed_data, twin_results, output_path):
    """Generates an executive, beautifully styled 2-page PDF report using PyMuPDF (fitz)."""
    logger.info(f"Generating PDF Career Report: {output_path}")
    
    # Create empty PDF
    doc = fitz.open()
    
    # Page 1: Cover & Profile Summary
    page1 = doc.new_page(width=595, height=842) # A4 size
    
    # Draw Background Accents (blue-indigo theme)
    # Header bar
    page1.draw_rect(fitz.Rect(0, 0, 595, 120), color=None, fill=(0.05, 0.08, 0.2), overlay=True)
    # Accent line
    page1.draw_line(fitz.Point(0, 120), fitz.Point(595, 120), color=(0.2, 0.35, 0.8), width=3)
    
    # Write Title
    page1.insert_text(fitz.Point(40, 55), "AI CAREER TWIN - EXECUTIVE INTELLIGENCE REPORT", fontsize=16, color=(1, 1, 1), fontname="helvetica-bold")
    page1.insert_text(fitz.Point(40, 85), f"Prepared for: Candidate | Date: {datetime.now().strftime('%Y-%m-%d')}", fontsize=11, color=(0.8, 0.8, 0.9), fontname="helvetica")
    
    # Main profile details
    page1.insert_text(fitz.Point(40, 160), "1. Candidate Digital Profile Summary", fontsize=14, color=(0.05, 0.08, 0.2), fontname="helvetica-bold")
    page1.draw_line(fitz.Point(40, 168), fitz.Point(555, 168), color=(0.8, 0.8, 0.8), width=1)
    
    page1.insert_text(fitz.Point(40, 195), f"Primary Skillset Domain: {parsed_data['deduced_role']}", fontsize=11, fontname="helvetica-bold")
    page1.insert_text(fitz.Point(40, 215), f"Estimated Market Experience: {parsed_data['experience_years']} Years", fontsize=11, fontname="helvetica")
    page1.insert_text(fitz.Point(40, 235), f"Email: {parsed_data['email']}  |  Phone: {parsed_data['phone']}", fontsize=10, fontname="helvetica")
    
    # Skills table
    page1.insert_text(fitz.Point(40, 275), "2. Core Skill Assessment & Density", fontsize=14, color=(0.05, 0.08, 0.2), fontname="helvetica-bold")
    page1.draw_line(fitz.Point(40, 283), fitz.Point(555, 283), color=(0.8, 0.8, 0.8), width=1)
    
    y = 310
    for cat, skills in parsed_data['skills_categorized'].items():
        if y > 460:
            break
        page1.insert_text(fitz.Point(50, y), f"{cat}:", fontsize=10, fontname="helvetica-bold", color=(0.2, 0.3, 0.6))
        skills_wrapped = ", ".join(skills[:8])
        if len(skills_wrapped) > 75:
            skills_wrapped = skills_wrapped[:72] + "..."
        page1.insert_text(fitz.Point(170, y), skills_wrapped, fontsize=10, fontname="helvetica")
        y += 22
        
    # Salary predict summary
    page1.insert_text(fitz.Point(40, 490), "3. AI Market Salary Valuation", fontsize=14, color=(0.05, 0.08, 0.2), fontname="helvetica-bold")
    page1.draw_line(fitz.Point(40, 498), fitz.Point(555, 498), color=(0.8, 0.8, 0.8), width=1)
    
    sal_pred = twin_results['salaries']
    page1.insert_text(fitz.Point(50, 525), "Current Value:", fontsize=10, fontname="helvetica-bold")
    page1.insert_text(fitz.Point(170, 525), f"${sal_pred['year_0']['predicted']:,} USD/Yr   (95% CI: ${sal_pred['year_0']['ci_lower']:,} - ${sal_pred['year_0']['ci_upper']:,})", fontsize=10, fontname="helvetica")
    
    page1.insert_text(fitz.Point(50, 550), "2-Year Projection:", fontsize=10, fontname="helvetica-bold")
    page1.insert_text(fitz.Point(170, 550), f"${sal_pred['year_2']['predicted']:,} USD/Yr   (95% CI: ${sal_pred['year_2']['ci_lower']:,} - ${sal_pred['year_2']['ci_upper']:,})", fontsize=10, fontname="helvetica")
    
    page1.insert_text(fitz.Point(50, 575), "5-Year Projection:", fontsize=10, fontname="helvetica-bold")
    page1.insert_text(fitz.Point(170, 575), f"${sal_pred['year_5']['predicted']:,} USD/Yr   (95% CI: ${sal_pred['year_5']['ci_lower']:,} - ${sal_pred['year_5']['ci_upper']:,})", fontsize=10, fontname="helvetica")
    
    # Audit Scores
    page1.insert_text(fitz.Point(40, 615), "4. Resume Audit Scores", fontsize=14, color=(0.05, 0.08, 0.2), fontname="helvetica-bold")
    page1.draw_line(fitz.Point(40, 623), fitz.Point(555, 623), color=(0.8, 0.8, 0.8), width=1)
    
    scores = twin_results['scores']
    page1.insert_text(fitz.Point(50, 650), f"Overall Score: {scores['overall_score']}/100", fontsize=11, fontname="helvetica-bold", color=(0.1, 0.5, 0.2))
    page1.insert_text(fitz.Point(220, 650), f"ATS Layout Score: {scores['ats_score']}/100", fontsize=10, fontname="helvetica")
    page1.insert_text(fitz.Point(380, 650), f"Skill Density Score: {scores['skill_score']}/100", fontsize=10, fontname="helvetica")
    page1.insert_text(fitz.Point(50, 675), f"Experience Score: {scores['experience_score']}/100", fontsize=10, fontname="helvetica")
    page1.insert_text(fitz.Point(220, 675), f"Project Score: {scores['project_score']}/100", fontsize=10, fontname="helvetica")
    page1.insert_text(fitz.Point(380, 675), f"Education Score: {scores['education_score']}/100", fontsize=10, fontname="helvetica")
    
    # Footer
    page1.draw_rect(fitz.Rect(0, 810, 595, 842), color=None, fill=(0.95, 0.95, 0.97), overlay=True)
    page1.insert_text(fitz.Point(40, 828), "AI Career Twin • Page 1 of 2", fontsize=8, color=(0.5, 0.5, 0.5), fontname="helvetica")
    
    # Page 2: Trajectory & Top Job Matches
    page2 = doc.new_page(width=595, height=842)
    
    page2.draw_rect(fitz.Rect(0, 0, 595, 60), color=None, fill=(0.05, 0.08, 0.2), overlay=True)
    page2.insert_text(fitz.Point(40, 35), "AI CAREER TWIN - CAREER INTELLIGENCE", fontsize=12, color=(1, 1, 1), fontname="helvetica-bold")
    
    # Career path progression
    page2.insert_text(fitz.Point(40, 100), "5. Predicted Career Growth Trajectory", fontsize=14, color=(0.05, 0.08, 0.2), fontname="helvetica-bold")
    page2.draw_line(fitz.Point(40, 108), fitz.Point(555, 108), color=(0.8, 0.8, 0.8), width=1)
    
    traj = twin_results['trajectory']['trajectory']
    y = 135
    for step in traj:
        page2.insert_text(fitz.Point(50, y), f"Step {step['step']}: {step['current_state']}  =>  {step['next_role']}", fontsize=10, fontname="helvetica-bold")
        page2.insert_text(fitz.Point(400, y), f"Transition Prob: {int(step['probability']*100)}%", fontsize=10, fontname="helvetica", color=(0.2, 0.5, 0.3))
        y += 20
        
    page2.insert_text(fitz.Point(50, y+5), f"Promotion Readiness Index: {twin_results['trajectory']['promotion_readiness_score']}%", fontsize=10, fontname="helvetica", color=(0.6, 0.2, 0.2))
    
    # Top job matches
    page2.insert_text(fitz.Point(40, y + 45), "6. Top Market Job Alignments", fontsize=14, color=(0.05, 0.08, 0.2), fontname="helvetica-bold")
    page2.draw_line(fitz.Point(40, y + 53), fitz.Point(555, y + 53), color=(0.8, 0.8, 0.8), width=1)
    
    jobs = twin_results['jobs']
    y_job = y + 75
    for i, job in enumerate(jobs[:5]):
        page2.insert_text(fitz.Point(50, y_job), f"{i+1}. {job['title']} at {job['company']}", fontsize=10, fontname="helvetica-bold")
        page2.insert_text(fitz.Point(430, y_job), f"Match: {job['match_score']}%", fontsize=10, fontname="helvetica-bold", color=(0.1, 0.5, 0.2))
        
        # Explain wrapped
        explain_txt = job['explain']
        if len(explain_txt) > 85:
            explain_txt = explain_txt[:82] + "..."
        page2.insert_text(fitz.Point(60, y_job + 15), explain_txt, fontsize=9, fontname="helvetica-oblique", color=(0.4, 0.4, 0.4))
        
        y_job += 38
        
    # Learning suggestions
    page2.insert_text(fitz.Point(40, y_job + 20), "7. Personalized Learning Strategy", fontsize=14, color=(0.05, 0.08, 0.2), fontname="helvetica-bold")
    page2.draw_line(fitz.Point(40, y_job + 28), fitz.Point(555, y_job + 28), color=(0.8, 0.8, 0.8), width=1)
    
    roadmaps = twin_results['roadmaps']
    page2.insert_text(fitz.Point(50, y_job + 50), "30-Day Plan:", fontsize=10, fontname="helvetica-bold", color=(0.2, 0.3, 0.6))
    page2.insert_text(fitz.Point(170, y_job + 50), roadmaps['plan_30'], fontsize=10, fontname="helvetica")
    
    page2.insert_text(fitz.Point(50, y_job + 75), "90-Day Plan:", fontsize=10, fontname="helvetica-bold", color=(0.2, 0.3, 0.6))
    page2.insert_text(fitz.Point(170, y_job + 75), roadmaps['plan_90'], fontsize=10, fontname="helvetica")
    
    page2.insert_text(fitz.Point(50, y_job + 100), "6-Month Plan:", fontsize=10, fontname="helvetica-bold", color=(0.2, 0.3, 0.6))
    page2.insert_text(fitz.Point(170, y_job + 100), roadmaps['plan_180'], fontsize=10, fontname="helvetica")
    
    # Footer
    page2.draw_rect(fitz.Rect(0, 810, 595, 842), color=None, fill=(0.95, 0.95, 0.97), overlay=True)
    page2.insert_text(fitz.Point(40, 828), "AI Career Twin • Page 2 of 2", fontsize=8, color=(0.5, 0.5, 0.5), fontname="helvetica")
    
    # Save PDF
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    doc.save(output_path)
    doc.close()
    logger.info(f"Successfully generated PDF report at: {output_path}")


# --- SECTION 7: END-TO-END ANALYZER ---

def generate_twin_analysis(filepath):
    """Executes the complete Career Twin intelligence flow on a resume file."""
    load_all_prediction_assets()
    
    # 1. Parse text
    resume_text = parse_resume_text(filepath)
    
    # 2. Extract entities
    parsed_resume = extract_resume_entities(resume_text)
    
    # 3. Match Jobs (top 20)
    top_matches = match_jobs(parsed_resume, top_n=20)
    
    # Determine target missing skills based on top matches
    all_missing_skills = []
    for match in top_matches[:5]:
        all_missing_skills.extend(match['missing_skills'])
    all_missing_skills = list(set(all_missing_skills))
    
    # Categorize missing skills
    skills_db = MODELS['skills_database']
    categorized_missing = {}
    for cat, list_s in skills_db.items():
        found = [s for s in list_s if s.lower() in all_missing_skills]
        if found:
            categorized_missing[cat] = found
            
    # 4. Predict Salaries (current, 2-yr, 5-yr)
    sal_forecast, sal_explain = predict_salary_forecast(
        role=parsed_resume['deduced_role'],
        exp_years=parsed_resume['experience_years'],
        work_setting='Remote',
        company_size=2.0
    )
    
    # 5. Career Trajectory
    trajectory = predict_career_trajectory(
        current_role=parsed_resume['deduced_role'],
        history_roles=None
    )
    
    # 6. Skill Gap & Learning Roadmap
    plan_30 = f"Focus on core languages: study {', '.join(all_missing_skills[:2]) if all_missing_skills else 'Advanced Python/SQL'}."
    plan_90 = f"Learn framework tooling: build projects using {', '.join(all_missing_skills[2:4]) if len(all_missing_skills) > 2 else 'Cloud/Docker'}."
    plan_180 = f"Target certifications: prepare for AWS/Kubernetes certifications and advanced implementations."
    
    roadmaps = {
        'plan_30': plan_30,
        'plan_90': plan_90,
        'plan_180': plan_180
    }
    
    # 7. Quality Scores
    scores = score_resume_quality(parsed_resume)
    
    # Assemble complete results dictionary
    twin_results = {
        'timestamp': datetime.now().isoformat(),
        'parsed_resume': parsed_resume,
        'jobs': top_matches,
        'salaries': sal_forecast,
        'salary_explain': sal_explain,
        'trajectory': trajectory,
        'scores': scores,
        'roadmaps': roadmaps,
        'missing_skills': all_missing_skills,
        'categorized_missing': categorized_missing
    }
    
    # Save to user history
    history_path = os.path.join("processed", "user_history.json")
    history_list = []
    if os.path.exists(history_path):
        try:
            with open(history_path, 'r', encoding='utf-8') as f:
                history_list = json.load(f)
        except Exception:
            history_list = []
            
    history_entry = {
        'name': parsed_resume['name'],
        'email': parsed_resume['email'],
        'role': parsed_resume['deduced_role'],
        'exp_years': parsed_resume['experience_years'],
        'score': scores['overall_score'],
        'timestamp': twin_results['timestamp']
    }
    history_list.append(history_entry)
    
    # Limit history list size to 20
    history_list = history_list[-20:]
    with open(history_path, 'w', encoding='utf-8') as f:
        json.dump(history_list, f, indent=4)
        
    return twin_results
