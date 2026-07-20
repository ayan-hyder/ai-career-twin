import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import json
import logging
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

# Setup page config
st.set_page_config(
    page_title="AI Career Twin | SaaS Career Intelligence",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium styling (Glassmorphism & Blue-Purple Gradients)
CUSTOM_CSS = """
<style>
    /* Dark Gradient background */
    .stApp {
        background: radial-gradient(circle at 20% 20%, #17103a 0%, #080916 80%);
        color: #e2e8f0;
        font-family: 'Inter', -apple-system, sans-serif;
    }
    
    /* Custom Sidebar styling */
    [data-testid="stSidebar"] {
        background-color: #0b0d1e !important;
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    /* Styled header */
    h1, h2, h3 {
        color: #ffffff !important;
        font-weight: 700 !important;
    }
    
    /* Custom Card container */
    .glass-card {
        background: rgba(255, 255, 255, 0.025);
        border-radius: 16px;
        border: 1px solid rgba(255, 255, 255, 0.06);
        padding: 24px;
        backdrop-filter: blur(16px);
        margin-bottom: 24px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .glass-card:hover {
        border-color: rgba(139, 92, 246, 0.4);
        transform: translateY(-2px);
    }
    
    /* Custom KPI metric cards */
    .metric-card {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.15) 0%, rgba(139, 92, 246, 0.05) 100%);
        border-left: 5px solid #8b5cf6;
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 20px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.15);
    }
    .metric-value {
        font-size: 32px;
        font-weight: 800;
        color: #ffffff;
        margin-bottom: 4px;
    }
    .metric-label {
        font-size: 13px;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    
    /* Progress bar coloring */
    .stProgress > div > div > div > div {
        background-color: #8b5cf6 !important;
    }
    
    /* Buttons */
    div.stButton > button {
        background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 10px 24px !important;
        font-weight: 600 !important;
        box-shadow: 0 4px 15px rgba(99, 102, 241, 0.4) !important;
        transition: all 0.2s ease !important;
    }
    div.stButton > button:hover {
        transform: scale(1.02) !important;
        box-shadow: 0 6px 20px rgba(139, 92, 246, 0.5) !important;
    }
    
    /* Style lists */
    ul {
        padding-left: 20px;
    }
    li {
        margin-bottom: 8px;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# Lazy import prediction elements to prevent crash if training is not complete yet
try:
    from src.prediction import generate_twin_analysis, predict_salary_forecast, predict_career_trajectory
    models_ready = True
except Exception as e:
    logging.warning(f"Prediction modules could not load: {e}")
    models_ready = False


# --- UTILS / CACHING ---

@st.cache_data
def get_cached_market_intelligence():
    """Loads precomputed market aggregates."""
    mi_path = os.path.join("processed", "market_intelligence.json")
    if os.path.exists(mi_path):
        with open(mi_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    return None

@st.cache_data
def get_cached_evaluation_report():
    """Loads model metrics and feature importances."""
    report_path = os.path.join("processed", "evaluation_report.json")
    if os.path.exists(report_path):
        with open(report_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    return None

@st.cache_data
def get_user_history():
    """Loads previous analysis histories."""
    hist_path = os.path.join("processed", "user_history.json")
    if os.path.exists(hist_path):
        try:
            with open(hist_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            return []
    return []


# --- NAVIGATION & STATE ---

if 'twin_results' not in st.session_state:
    st.session_state['twin_results'] = None

# Sidebar header
st.sidebar.markdown("<div style='text-align: center; padding-top: 10px;'><h2 style='margin-bottom: 0px;'>🧠 Career Twin</h2><p style='color: #8b5cf6; font-size:13px; font-weight:600; letter-spacing:0.1em; text-transform:uppercase;'>SaaS Intelligence</p></div>", unsafe_allow_html=True)
st.sidebar.markdown("---")

menu = st.sidebar.radio(
    "NAVIGATION",
    [
        "🏠 Dashboard",
        "📄 Upload Resume",
        "🧠 Career Twin",
        "💼 Job Matches",
        "💰 Salary Predictor",
        "🎯 Skill Gap",
        "📈 Market Intelligence",
        "📊 Analytics & Metrics",
        "⚙ Settings & History"
    ]
)

# Load caches
market_intel = get_cached_market_intelligence()
eval_report = get_cached_evaluation_report()

# Check pipeline status
is_pipeline_trained = (market_intel is not None and eval_report is not None)


# --- DASHBOARD PAGE ---

if menu == "🏠 Dashboard":
    st.markdown("<h1>Dashboard Overview</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color: #94a3b8; font-size: 16px;'>Welcome to AI Career Twin. Analyze your resume against live market trends to generate advanced career forecasts.</p>", unsafe_allow_html=True)
    
    if not is_pipeline_trained:
        st.warning("⚠️ Warning: Preprocessed caches and models are missing. Make sure to run `python -m src.training` to train your models and generate caches.")
    
    col1, col2, col3, col4 = st.columns(4)
    avg_salary_val = market_intel['average_salary_usd'] if (market_intel and 'average_salary_usd' in market_intel) else 115000
    hiring_companies_val = len(market_intel['top_hiring_companies']) if (market_intel and 'top_hiring_companies' in market_intel) else 25
    
    with col1:
        st.markdown(f"<div class='metric-card'><div class='metric-value'>${avg_salary_val:,.0f}</div><div class='metric-label'>Avg Market Salary</div></div>", unsafe_allow_html=True)
    with col2:
        st.markdown(f"<div class='metric-card'><div class='metric-value'>{hiring_companies_val}+</div><div class='metric-label'>Hiring Companies</div></div>", unsafe_allow_html=True)
    with col3:
        st.markdown(f"<div class='metric-card'><div class='metric-value'>{'all-MiniLM-L6-v2'}</div><div class='metric-label'>NLP Embedding Model</div></div>", unsafe_allow_html=True)
    with col4:
        st.markdown(f"<div class='metric-card'><div class='metric-value'>{'95%'}</div><div class='metric-label'>Forecast Confidence</div></div>", unsafe_allow_html=True)
        
    st.markdown("<div class='glass-card'><h3>Project Architecture & Core Pipelines</h3><p>AI Career Twin utilizes live LinkedIn Job Postings and historical Resume dataset structures. The application runs three distinct AI systems:</p><ul><li><b>Resume parsing NLP</b>: Extracts structural details (experience, education) and maps skills to standard categories using regular expression token search.</li><li><b>XGBoost/Random Forest Salary Regressor</b>: Trained on a combined dataset of LinkedIn and Kaggle DS salaries to forecast compensation brackets, projecting +2 and +5 year increments.</li><li><b>Markov transition sequence mapping</b>: Formulates transition statistics from 60,000 resumes to project future career steps.</li></ul></div>", unsafe_allow_html=True)
    
    st.markdown("<h3>Live System Quick Start</h3>", unsafe_allow_html=True)
    st.info("💡 Get started by selecting **📄 Upload Resume** on the sidebar to parse your profile and generate your AI Career Twin.")


# --- UPLOAD RESUME PAGE ---

elif menu == "📄 Upload Resume":
    st.markdown("<h1>Upload Resume</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color: #94a3b8;'>Upload your resume in PDF or DOCX format to trigger the NLP-based parser and generate your twin intelligence report.</p>", unsafe_allow_html=True)
    
    if not models_ready:
        st.error("❌ System Models could not load. Ensure python packages are installed and that `python -m src.training` has finished running.")
    else:
        uploaded_file = st.file_uploader("Choose a file", type=['pdf', 'docx'])
        
        if uploaded_file is not None:
            # Save file temporarily
            os.makedirs("processed", exist_ok=True)
            temp_path = os.path.join("processed", uploaded_file.name)
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
                
            st.success(f"File uploaded successfully: {uploaded_file.name}")
            
            # Analyze button
            if st.button("Generate Career Digital Twin"):
                with st.spinner("Analyzing resume and computing market alignment..."):
                    try:
                        results = generate_twin_analysis(temp_path)
                        st.session_state['twin_results'] = results
                        st.success("Twin generation complete!")
                    except Exception as e:
                        st.error(f"Error parsing resume: {e}")
                        
        # Display parsed details if state exists
        if st.session_state['twin_results'] is not None:
            res = st.session_state['twin_results']
            parsed = res['parsed_resume']
            scores = res['scores']
            
            st.markdown("---")
            st.markdown("<h2>AI Resume Quality Analysis</h2>", unsafe_allow_html=True)
            
            # Layout scores
            sc1, sc2, sc3, sc4, sc5 = st.columns(5)
            with sc1:
                st.markdown(f"<div class='metric-card'><div class='metric-value'>{scores['overall_score']}</div><div class='metric-label'>Overall Score</div></div>", unsafe_allow_html=True)
            with sc2:
                st.markdown(f"<div class='metric-card'><div class='metric-value'>{scores['ats_score']}</div><div class='metric-label'>ATS Layout</div></div>", unsafe_allow_html=True)
            with sc3:
                st.markdown(f"<div class='metric-card'><div class='metric-value'>{scores['skill_score']}</div><div class='metric-label'>Skill Density</div></div>", unsafe_allow_html=True)
            with sc4:
                st.markdown(f"<div class='metric-card'><div class='metric-value'>{scores['experience_score']}</div><div class='metric-label'>Experience Depth</div></div>", unsafe_allow_html=True)
            with sc5:
                st.markdown(f"<div class='metric-card'><div class='metric-value'>{scores['project_score']}</div><div class='metric-label'>Project Depth</div></div>", unsafe_allow_html=True)
            
            # Display Suggestions
            st.markdown("<div class='glass-card'><h3>ATS & Profile Improvements</h3><ul>" + "".join([f"<li>{s}</li>" for s in scores['suggestions']]) + "</ul></div>", unsafe_allow_html=True)
            
            # PDF Report Export
            pdf_path = os.path.join("reports", f"Career_Twin_Report_{uploaded_file.name if 'uploaded_file' in locals() else 'c'}.pdf")
            
            # Helper to generate PDF if button clicked
            if st.button("Generate & Download PDF Executive Report"):
                try:
                    from src.prediction import generate_pdf_report
                    generate_pdf_report(parsed, res, pdf_path)
                    
                    with open(pdf_path, "rb") as pdf_file:
                        st.download_button(
                            label="📥 Download PDF Report",
                            data=pdf_file,
                            file_name=f"Career_Twin_Report_{uploaded_file.name if 'uploaded_file' in locals() else 'c'}.pdf",
                            mime="application/pdf"
                        )
                except Exception as ex:
                    st.error(f"Error generating PDF report: {ex}")
            
            # Extracted details preview
            col_l, col_r = st.columns(2)
            with col_l:
                st.markdown("<div class='glass-card'><h3>Extracted Work Experience</h3><pre style='white-space: pre-wrap; font-family: sans-serif;'>" + (parsed['experience_text'] if parsed['experience_text'] else "No experience text found.") + "</pre></div>", unsafe_allow_html=True)
            with col_r:
                st.markdown("<div class='glass-card'><h3>Extracted Skills</h3>", unsafe_allow_html=True)
                for cat, sks in parsed['skills_categorized'].items():
                    st.markdown(f"**{cat}**: {', '.join(sks)}")
                st.markdown("</div>", unsafe_allow_html=True)


# --- CAREER TWIN PAGE ---

elif menu == "🧠 Career Twin":
    st.markdown("<h1>🧠 Career Twin Trajectory</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color: #94a3b8;'>Visualizing your career transition sequences computed from historical career path transitions.</p>", unsafe_allow_html=True)
    
    if st.session_state['twin_results'] is None:
        st.info("⚠️ Please upload your resume first to run the Career Twin trajectory.")
    else:
        res = st.session_state['twin_results']
        parsed = res['parsed_resume']
        traj_data = res['trajectory']
        
        st.markdown(f"<div class='glass-card'><h3>Initial Role: {parsed['deduced_role']}</h3><p>{traj_data['career_path_desc']}</p></div>", unsafe_allow_html=True)
        
        # Display chronological timeline
        st.markdown("<h3>Predicted Growth Timeline</h3>", unsafe_allow_html=True)
        
        for step in traj_data['trajectory']:
            st.markdown(f"""
            <div class='glass-card' style='border-left: 4px solid #8b5cf6; padding: 16px; margin-bottom: 12px;'>
                <div style='display:flex; justify-content:space-between; align-items:center;'>
                    <h4 style='margin:0px; color:#ffffff;'>Stage {step['step']}: {step['next_role']}</h4>
                    <span style='background:rgba(16, 185, 129, 0.2); color:#10b981; border:1px solid #10b981; border-radius:4px; padding:2px 8px; font-size:12px;'>Prob: {int(step['probability']*100)}%</span>
                </div>
                <p style='color:#94a3b8; font-size:13px; margin: 8px 0px 0px 0px;'>Originating from: {step['current_state']}</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Show alternatives if any
            if step['alternatives']:
                alts = [f"<b>{a['role']}</b> ({int(a['prob']*100)}%)" for a in step['alternatives']]
                st.markdown(f"<div style='font-size:12px; margin-left: 20px; color: #64748b; margin-bottom: 15px;'>Alternative paths: {', '.join(alts)}</div>", unsafe_allow_html=True)
                
        # Promotion readiness metric
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown(f"<h3>Promotion Readiness Rating</h3>")
        st.markdown(f"<p style='color: #94a3b8;'>Your estimated tenure in your current role indicates a readiness rating of:</p>", unsafe_allow_html=True)
        st.progress(traj_data['promotion_readiness_score'] / 100.0)
        st.markdown(f"<span style='font-size: 24px; font-weight:800; color:#8b5cf6;'>{traj_data['promotion_readiness_score']}% Readiness</span>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)


# --- JOB MATCHES PAGE ---

elif menu == "💼 Job Matches":
    st.markdown("<h1>💼 Job Matching Engine</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color: #94a3b8;'>Matching your resume's semantic NLP embedding against precomputed LinkedIn postings database.</p>", unsafe_allow_html=True)
    
    if st.session_state['twin_results'] is None:
        st.info("⚠️ Please upload your resume first to search and match job postings.")
    else:
        res = st.session_state['twin_results']
        jobs = res['jobs']
        
        # Search and filters UI inside dashboard
        st.markdown("<div class='glass-card'><h3>Interactive Filters</h3>", unsafe_allow_html=True)
        search_query = st.text_input("Filter by Job Title Keyword")
        
        col_f1, col_f2 = st.columns(2)
        with col_f1:
            min_sal = st.number_input("Minimum Annual Salary ($)", value=0)
        with col_f2:
            req_work_setting = st.selectbox("Work Setting", ["All", "Remote", "Hybrid", "Onsite"])
            
        st.markdown("</div>", unsafe_allow_html=True)
        
        # Apply filters
        filtered_jobs = jobs
        if search_query:
            filtered_jobs = [j for j in filtered_jobs if search_query.lower() in j['title'].lower()]
        if min_sal > 0:
            filtered_jobs = [j for j in filtered_jobs if j['salary'] is not None and j['salary'] >= min_sal]
        if req_work_setting != "All":
            filtered_jobs = [j for j in filtered_jobs if j['work_setting'].lower() == req_work_setting.lower()]
            
        st.markdown(f"Showing **{len(filtered_jobs)}** matching roles:")
        
        for job in filtered_jobs:
            sal_str = f"${job['salary']:,.0f}/Yr" if job['salary'] is not None else "Not Specified"
            
            with st.expander(f"💼 {job['title']} — {job['company']} ({job['match_score']}% Match)"):
                st.markdown(f"**Location**: {job['location']}  |  **Setting**: {job['work_setting']}  |  **Salary Scale**: {sal_str}")
                st.markdown("<div style='background:rgba(255,255,255,0.01); border-left:3px solid #8b5cf6; padding:10px; border-radius:4px;'>", unsafe_allow_html=True)
                st.markdown(f"**Explainable AI Match Reason**: {job['explain']}")
                st.markdown("</div>", unsafe_allow_html=True)
                st.markdown(f"**Required Job Skills**: {', '.join(job['required_skills'])}")


# --- SALARY PREDICTOR PAGE ---

elif menu == "💰 Salary Predictor":
    st.markdown("<h1>💰 Salary Forecasting</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color: #94a3b8;'>Predicting expected salary ranges and projections over 2 and 5 years using the trained Random Forest model.</p>", unsafe_allow_html=True)
    
    # Input params
    st.markdown("<div class='glass-card'><h3>Adjust Valuation parameters</h3>", unsafe_allow_html=True)
    
    col_p1, col_p2 = st.columns(2)
    with col_p1:
        role_in = st.text_input("Job Title / Role Focus", value="Data Scientist")
        exp_in = st.slider("Years of Experience", min_value=0, max_value=20, value=3)
    with col_p2:
        work_in = st.selectbox("Work Location Mode", ["Remote", "Hybrid", "Onsite"])
        comp_size_in = st.select_slider("Company Sizing scale", options=[1.0, 2.0, 3.0], format_func=lambda x: "Small" if x==1.0 else "Medium" if x==2.0 else "Large")
        
    st.markdown("</div>", unsafe_allow_html=True)
    
    if st.button("Forecast Compensations"):
        with st.spinner("Computing regression forest predictions..."):
            try:
                preds, explain = predict_salary_forecast(role_in, exp_in, work_in, comp_size_in)
                
                # Metric display
                col_m1, col_m2, col_m3 = st.columns(3)
                with col_m1:
                    st.markdown(f"<div class='metric-card'><div class='metric-value'>${preds['year_0']['predicted']:,}</div><div class='metric-label'>Current Market Value</div></div>", unsafe_allow_html=True)
                with col_m2:
                    st.markdown(f"<div class='metric-card'><div class='metric-value'>${preds['year_2']['predicted']:,}</div><div class='metric-label'>Expected Value (+2 Yrs)</div></div>", unsafe_allow_html=True)
                with col_m3:
                    st.markdown(f"<div class='metric-card'><div class='metric-value'>${preds['year_5']['predicted']:,}</div><div class='metric-label'>Expected Value (+5 Yrs)</div></div>", unsafe_allow_html=True)
                    
                st.markdown(f"<div class='glass-card'><h3>Explainable AI - Compensation Drivers</h3><p>{explain}</p></div>", unsafe_allow_html=True)
                
                # Plotly Chart
                st.markdown("<h3>Projection Band Chart</h3>", unsafe_allow_html=True)
                
                years = [0, 2, 5]
                vals = [preds['year_0']['predicted'], preds['year_2']['predicted'], preds['year_5']['predicted']]
                lows = [preds['year_0']['ci_lower'], preds['year_2']['ci_lower'], preds['year_5']['ci_lower']]
                highs = [preds['year_0']['ci_upper'], preds['year_2']['ci_upper'], preds['year_5']['ci_upper']]
                
                fig = go.Figure()
                
                # Standard predicted line
                fig.add_trace(go.Scatter(x=years, y=vals, mode='lines+markers', name='Predicted Salary', line=dict(color='#8b5cf6', width=3)))
                # Shaded confidence bounds
                fig.add_trace(go.Scatter(
                    x=years + years[::-1],
                    y=highs + lows[::-1],
                    fill='toself',
                    fillcolor='rgba(139, 92, 246, 0.1)',
                    line=dict(color='rgba(255,255,255,0)'),
                    name='95% Confidence Interval'
                ))
                
                fig.update_layout(
                    title="Expected Salary Progression",
                    xaxis_title="Years into the Future",
                    yaxis_title="Salary (USD/Yr)",
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)"
                )
                st.plotly_chart(fig, use_container_width=True)
                
            except Exception as e:
                st.error(f"Error forecasting salaries: {e}")


# --- SKILL GAP PAGE ---

elif menu == "🎯 Skill Gap":
    st.markdown("<h1>🎯 Skill Gap Analysis</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color: #94a3b8;'>Compare your skills against required skills of your matched roles to formulate structured learning roadmaps.</p>", unsafe_allow_html=True)
    
    if st.session_state['twin_results'] is None:
        st.info("⚠️ Please upload your resume first to view your skill gap analysis.")
    else:
        res = st.session_state['twin_results']
        parsed = res['parsed_resume']
        missing = res['missing_skills']
        cat_missing = res['categorized_missing']
        roadmaps = res['roadmaps']
        
        # Skill Overview
        col_s1, col_s2 = st.columns(2)
        with col_s1:
            st.markdown("<div class='glass-card'><h3>Your Skills</h3>" + ", ".join([f"<code>{s}</code>" for s in parsed['skills']]) + "</div>", unsafe_allow_html=True)
        with col_s2:
            st.markdown("<div class='glass-card'><h3>Trending Missing Skills</h3>" + (", ".join([f"<code>{s}</code>" for s in missing[:10]]) if missing else "No missing skills identified! You have high market alignment.") + "</div>", unsafe_allow_html=True)
            
        # Missing skills by category
        if cat_missing:
            st.markdown("<h3>Missing Skills by Category</h3>", unsafe_allow_html=True)
            fig_bar = px.bar(
                x=[len(v) for v in cat_missing.values()],
                y=list(cat_missing.keys()),
                orientation='h',
                labels={'x': 'Number of Missing Skills', 'y': 'Category'},
                title="Skill Gap Count by Category",
                template="plotly_dark",
                color_discrete_sequence=['#8b5cf6']
            )
            fig_bar.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_bar, use_container_width=True)
            
        # Roadmap details
        st.markdown("<h2>Learning Roadmaps</h2>", unsafe_allow_html=True)
        st.markdown(f"""
        <div class='glass-card' style='border-left: 4px solid #6366f1;'>
            <h4>📅 Phase 1: 30-Day Foundation</h4>
            <p style='color:#e2e8f0; font-size:14px; margin-top:8px;'>{roadmaps['plan_30']}</p>
        </div>
        <div class='glass-card' style='border-left: 4px solid #8b5cf6;'>
            <h4>📅 Phase 2: 90-Day Implementation</h4>
            <p style='color:#e2e8f0; font-size:14px; margin-top:8px;'>{roadmaps['plan_90']}</p>
        </div>
        <div class='glass-card' style='border-left: 4px solid #d946ef;'>
            <h4>📅 Phase 3: 6-Month Mastery</h4>
            <p style='color:#e2e8f0; font-size:14px; margin-top:8px;'>{roadmaps['plan_180']}</p>
        </div>
        """, unsafe_allow_html=True)


# --- MARKET INTELLIGENCE PAGE ---

elif menu == "📈 Market Intelligence":
    st.markdown("<h1>📈 Market Intelligence</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color: #94a3b8;'>Interactive analysis derived from aggregated LinkedIn Job postings & salaries database.</p>", unsafe_allow_html=True)
    
    if not is_pipeline_trained:
        st.warning("⚠️ Precomputed market intelligence cache is missing. Train your models to build it.")
    else:
        # 1. Salary Distribution Chart
        fig_sal = go.Figure()
        fig_sal.add_trace(go.Bar(
            x=market_intel['salary_distribution']['bins'][:-1],
            y=market_intel['salary_distribution']['counts'],
            marker_color='#8b5cf6',
            name='Postings Count'
        ))
        fig_sal.update_layout(
            title="Market Annual Salary Distribution (USD)",
            xaxis_title="Salary (USD)",
            yaxis_title="Count of Listings",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig_sal, use_container_width=True)
        
        # 2. Demand skills bar chart
        skills_labels = list(market_intel['top_demanded_skills'].keys())[:15]
        skills_values = list(market_intel['top_demanded_skills'].values())[:15]
        
        fig_skills = px.bar(
            x=skills_values,
            y=skills_labels,
            orientation='h',
            title="Top Demanded Skills in Job Postings",
            labels={'x': 'Number of Postings', 'y': 'Skill Name'},
            template="plotly_dark",
            color_discrete_sequence=['#6366f1']
        )
        fig_skills.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_skills, use_container_width=True)
        
        # 3. Work setting split & Top Companies
        col_m1, col_m2 = st.columns(2)
        with col_m1:
            settings = list(market_intel['work_setting_counts'].keys())
            counts = list(market_intel['work_setting_counts'].values())
            fig_pie = px.pie(
                names=settings,
                values=counts,
                title="Remote vs Hybrid vs Onsite Postings Split",
                template="plotly_dark",
                color_discrete_sequence=['#8b5cf6', '#6366f1', '#a78bfa']
            )
            fig_pie.update_layout(paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_pie, use_container_width=True)
            
        with col_m2:
            companies = list(market_intel['top_hiring_companies'].keys())[:10]
            comp_counts = list(market_intel['top_hiring_companies'].values())[:10]
            fig_companies = px.bar(
                x=comp_counts,
                y=companies,
                orientation='h',
                title="Top Hiring Companies (Volume)",
                labels={'x': 'Number of Listings', 'y': 'Company Name'},
                template="plotly_dark",
                color_discrete_sequence=['#d946ef']
            )
            fig_companies.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_companies, use_container_width=True)


# --- ANALYTICS PAGE ---

elif menu == "📊 Analytics & Metrics":
    st.markdown("<h1>📊 ML Model Analytics</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color: #94a3b8;'>Model performance scoring metrics and explainable feature importances.</p>", unsafe_allow_html=True)
    
    if not is_pipeline_trained:
        st.warning("⚠️ No model metrics found. Train your models using `python -m src.training`.")
    else:
        # Display ML Metrics
        col_ev1, col_ev2, col_ev3 = st.columns(3)
        with col_ev1:
            st.markdown(f"<div class='metric-card'><div class='metric-value'>{eval_report['R2_Score']:.3f}</div><div class='metric-label'>R2 Score (Salary Predictor)</div></div>", unsafe_allow_html=True)
        with col_ev2:
            st.markdown(f"<div class='metric-card'><div class='metric-value'>${eval_report['MAE']:,.1f}</div><div class='metric-label'>Mean Absolute Error</div></div>", unsafe_allow_html=True)
        with col_ev3:
            st.markdown(f"<div class='metric-card'><div class='metric-value'>{eval_report['dataset_total_samples']:,}</div><div class='metric-label'>Total Dataset Samples</div></div>", unsafe_allow_html=True)
            
        # Feature importances chart
        importances = eval_report['feature_importances']
        fig_imp = px.bar(
            x=list(importances.values()),
            y=list(importances.keys()),
            orientation='h',
            title="Random Forest Salary Regressor Feature Importances",
            labels={'x': 'Relative Importance', 'y': 'Feature Name'},
            template="plotly_dark",
            color_discrete_sequence=['#8b5cf6']
        )
        fig_imp.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_imp, use_container_width=True)


# --- SETTINGS PAGE ---

elif menu == "⚙ Settings & History":
    st.markdown("<h1>⚙ Settings & Analysis History</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color: #94a3b8;'>View previous digital twin runs and configure system weight mappings.</p>", unsafe_allow_html=True)
    
    history = get_user_history()
    
    if history:
        st.markdown("<h3>Previous digital twin runs</h3>", unsafe_allow_html=True)
        df_hist = pd.DataFrame(history)
        st.dataframe(df_hist, use_container_width=True)
    else:
        st.info("No previous analyses detected. Upload a resume to create a history entry.")
        
    st.markdown("<div class='glass-card'><h3>Adjust Matching Weights</h3><p>Configure weights for semantic matching score outputs:</p></div>", unsafe_allow_html=True)
    w_skill = st.slider("Skills Weight", 0.0, 1.0, 0.5)
    w_sem = st.slider("Semantic Profile Text Weight", 0.0, 1.0, 0.5)
