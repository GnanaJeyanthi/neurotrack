from fpdf import FPDF
from datetime import datetime

def generate_pdf_report(data, filename="report.pdf"):
    """
    Generates a PDF report for the health analysis.
    """
    pdf = FPDF()
    pdf.add_page()
    
    # Header
    pdf.set_font("Arial", 'B', 16)
    pdf.cell(200, 10, txt="Neurological Health Assessment Report", ln=True, align='C')
    pdf.ln(10)
    
    # Date and Time
    pdf.set_font("Arial", size=10)
    pdf.cell(200, 10, txt=f"Report Generated On: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True, align='R')
    pdf.ln(5)
    
    # Patient Data Section
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(200, 10, txt="Input Parameters (Physiological Signals):", ln=True)
    pdf.set_font("Arial", size=11)
    
    # Table like structure
    pdf.cell(100, 10, txt=f"Heart Rate:", border=0)
    pdf.cell(100, 10, txt=f"{data['heart_rate']:.2f} BPM", border=0, ln=True)
    
    pdf.cell(100, 10, txt=f"HRV (Heart Rate Variability):", border=0)
    pdf.cell(100, 10, txt=f"{data['hrv']:.2f} ms", border=0, ln=True)
    
    pdf.cell(100, 10, txt=f"Motion / Tremor Index:", border=0)
    pdf.cell(100, 10, txt=f"{data['motion']:.2f} / 10", border=0, ln=True)
    
    pdf.cell(100, 10, txt=f"Stress Level Index:", border=0)
    pdf.cell(100, 10, txt=f"{data['stress_level']:.2f} / 100", border=0, ln=True)
    
    pdf.ln(10)
    
    # Prediction Results
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(200, 10, txt="Analysis Results:", ln=True)
    
    pdf.set_font("Arial", size=11)
    status = "Elevated Risk" if data['prediction'] == 1 else "Normal Range"
    pdf.cell(100, 10, txt=f"System Observation:", border=0)
    pdf.cell(100, 10, txt=status, border=0, ln=True)
    
    pdf.set_font("Arial", 'B', 11)
    pdf.cell(100, 10, txt=f"Risk Category:", border=0)
    pdf.cell(100, 10, txt=data['risk_level'], border=0, ln=True)
    
    if 'probability' in data:
        pdf.set_font("Arial", size=11)
        pdf.cell(100, 10, txt=f"Model Confidence Score:", border=0)
        pdf.cell(100, 10, txt=f"{data['probability']*100:.1f}%", border=0, ln=True)
    
    if 'sleep_quality' in data:
        pdf.cell(100, 10, txt=f"Sleep Quality:", border=0)
        pdf.cell(100, 10, txt=data['sleep_quality'], border=0, ln=True)
        
    if 'activity_level' in data:
        pdf.cell(100, 10, txt=f"Activity Level:", border=0)
        pdf.cell(100, 10, txt=data['activity_level'], border=0, ln=True)
    
    pdf.ln(10)
    
    # Interpretation
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(200, 10, txt="Clinical Interpretation & Insights:", ln=True)
    pdf.set_font("Arial", 'I', 11)
    
    if 'explanation' in data and data['explanation']:
        pdf.multi_cell(0, 10, txt=f"AI Insight: {data['explanation']}")
    else:
        interpretation = ""
        if data['risk_level'] == "High":
            interpretation = "The system detected significant irregularities in physiological patterns. Immediate attention or rest is recommended."
        elif data['risk_level'] == "Medium":
            interpretation = "Moderate deviations in autonomic indicators were observed. This may indicate early signs of fatigue."
        else:
            interpretation = "Physiological signals are within the normal range."
        pdf.multi_cell(0, 10, txt=interpretation)
    
    pdf.ln(20)
    
    # Footer
    pdf.set_font("Arial", size=8)
    pdf.multi_cell(0, 5, txt="This system is designed for early risk assessment and monitoring. The observations are based on physiological signal analysis and localized data processing to ensure user privacy.")
    
    pdf.output(filename)
    return filename
