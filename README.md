# NeuroTrack: Physiological Monitoring for Neurological Health

NeuroTrack is a student-developed system designed to monitor and assess physiological signals that correlate with neurological health. The project implements a Machine Learning model to evaluate risks in real-time, providing users with a private and professional monitoring tool.

## 🌟 Key Features
- **Interactive Workspace:** A modern dashboard designed to simulate a health-tracking wearable.
- **Predictive Analysis:** Uses a Random Forest algorithm to assess risk based on Heart Rate, HRV, Motion, and Stress indices.
- **Immediate Feedback:** Real-time voice notifications for instant awareness of risk status.
- **Privacy-Focused:** All data is processed and stored locally using MongoDB, ensuring no sensitive information leaves the device.
- **Assessment Reports:** Generates professional-grade PDF reports summarizing the monitoring findings.

## 🛠️ Project Components
- `app.py`: The primary interface for real-time monitoring.
- `model_training.py`: The training logic used to develop the assessment model.
- `database.py`: Manages localized data storage in MongoDB.
- `report_generator.py`: Handles the automated creation of assessment documents.
- `dataset.csv`: The dataset used to calibrate the monitoring system.
- `model.pkl`: The trained model used for prediction.

## 📦 Getting Started

1. **Prerequisites:**
   - Python 3.8 or higher.
   - MongoDB Community Server (running locally on `localhost:27017`).

2. **Installation:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Running the System:**
   ```bash
   streamlit run app.py
   ```

## 📝 Important Note
This system is designed for early risk assessment and monitoring. It is an implementation project focused on physiological signal analysis and localized data processing.

---
**Privacy Statement:** This project is built with a focus on data security. All records, inputs, and generated reports remain strictly on your local machine.
