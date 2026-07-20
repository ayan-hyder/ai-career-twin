import os
import json
import logging
from src.data_loader import load_json_data
from src.prediction import generate_twin_analysis, generate_pdf_report

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def create_mock_pdf_resume(resume_data, output_path):
    """Programmatically builds a PDF resume from JSON text using PyMuPDF."""
    import fitz
    logger.info(f"Creating mock PDF resume at: {output_path}")
    
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    
    # Title
    page.insert_text(fitz.Point(50, 80), resume_data['name'].upper(), fontsize=18, fontname="helvetica-bold")
    page.insert_text(fitz.Point(50, 105), "Software Industry Candidate Profile", fontsize=10, fontname="helvetica-oblique")
    
    # Body text
    y = 150
    lines = resume_data['resume_text'].split('\n')
    for line in lines:
        if y > 800:
            break
        # Format section titles
        if line.startswith(("Education:", "Experience:", "Skills:")):
            page.insert_text(fitz.Point(50, y), line, fontsize=12, fontname="helvetica-bold")
            y += 20
        else:
            page.insert_text(fitz.Point(60, y), line, fontsize=10, fontname="helvetica")
            y += 18
            
    doc.save(output_path)
    doc.close()
    logger.info("Mock PDF resume generated successfully.")

def run_integration_test():
    logger.info("="*50)
    logger.info("STARTING INTEGRATION TEST")
    logger.info("="*50)
    
    # 1. Load test resumes json
    try:
        processed_resumes_path = os.path.join("processed", "test_resumes.json")
        if os.path.exists(processed_resumes_path):
            with open(processed_resumes_path, 'r', encoding='utf-8') as f:
                resumes = json.load(f)
            logger.info("Loaded test resumes from processed/test_resumes.json")
        else:
            resumes = load_json_data("test_resumes.json")
        alice = resumes[0]
        logger.info(f"Loaded mock resume for: {alice['name']}")
    except Exception as e:
        logger.error(f"Failed to load test resumes: {e}")
        return False
        
    # 2. Write mock PDF
    pdf_in_path = os.path.join("processed", "test_resume_alice.pdf")
    os.makedirs("processed", exist_ok=True)
    create_mock_pdf_resume(alice, pdf_in_path)
    
    # 3. Run Analysis Pipeline
    logger.info("Running twin analysis pipeline on generated PDF...")
    try:
        results = generate_twin_analysis(pdf_in_path)
        logger.info("Pipeline executed successfully!")
        
        # Log key values
        logger.info(f"Deduced Role: {results['parsed_resume']['deduced_role']}")
        logger.info(f"Overall Career Score: {results['scores']['overall_score']}/100")
        logger.info(f"Current predicted salary: ${results['salaries']['year_0']['predicted']:,} USD/Yr")
        logger.info(f"Likely next role: {results['trajectory']['trajectory'][0]['next_role'] if results['trajectory']['trajectory'] else 'N/A'}")
        logger.info(f"Total matching jobs found: {len(results['jobs'])}")
        
    except Exception as e:
        logger.error(f"Pipeline crashed during execution: {e}")
        import traceback
        traceback.print_exc()
        return False
        
    # 4. Generate Output Report
    pdf_out_path = os.path.join("reports", "Career_Twin_Report_Alice_Johnson.pdf")
    os.makedirs("reports", exist_ok=True)
    logger.info("Generating PDF career report...")
    try:
        generate_pdf_report(results['parsed_resume'], results, pdf_out_path)
        logger.info(f"Integration report generated successfully at: {pdf_out_path}")
    except Exception as e:
        logger.error(f"Failed to generate report PDF: {e}")
        return False
        
    logger.info("="*50)
    logger.info("INTEGRATION TEST PASSED SUCCESSFULLY")
    logger.info("="*50)
    return True

if __name__ == "__main__":
    run_integration_test()
