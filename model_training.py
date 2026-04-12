import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os
import glob

def load_and_combine_data(directory):
    print(f"Reading CSV files from {directory}...")
    all_files = glob.glob(os.path.join(directory, "*.csv"))
    
    if not all_files:
        # Check if dataset.csv exists as a fallback
        if os.path.exists("dataset.csv"):
            print("Using existing dataset.csv for training.")
            return pd.read_csv("dataset.csv")
        print("No CSV files found!")
        return None
    
    df_list = []
    for file in all_files:
        temp_df = pd.read_csv(file)
        df_list.append(temp_df)
    
    combined_df = pd.concat(df_list, ignore_index=True)
    print(f"Total rows combined: {len(combined_df)}")
    print(f"Dataset shape: {combined_df.shape}")
    
    return combined_df

def preprocess_pd_data(df):
    """
    Transforms raw sensor segments into the 4 features expected by app.py.
    """
    print("Preprocessing and engineering physiological features...")
    
    # Handle missing values
    df = df.dropna()
    
    # Extract raw signal columns (assume indices 0-359 or first 360 columns)
    # Check if we have the engineered 'heart_rate' already in dataset.csv 
    # (if we loaded dataset.csv directly)
    if 'heart_rate' in df.columns and 'prediction' in df.columns:
        return df[['heart_rate', 'hrv', 'motion', 'stress_level', 'prediction']]

    # Filter columns that are numeric and not 'Label'
    feature_cols = [col for col in df.columns if col != 'Label' and str(col).isdigit()]
    raw_data = df[feature_cols]
    
    # 1. Heart Rate (Simulated Scale 40-180)
    hr_raw = raw_data.mean(axis=1)
    heart_rate = ((hr_raw - hr_raw.min()) / (hr_raw.max() - hr_raw.min())) * (180 - 40) + 40
    
    # 2. HRV (Simulated Scale 10-150 ms)
    hrv_raw = raw_data.std(axis=1)
    hrv = ((hrv_raw - hrv_raw.min()) / (hrv_raw.max() - hrv_raw.min())) * (150 - 10) + 10
    
    # 3. Motion (Simulated Scale 0-10)
    motion_raw = raw_data.max(axis=1) - raw_data.min(axis=1)
    motion = ((motion_raw - motion_raw.min()) / (motion_raw.max() - motion_raw.min())) * 10
    
    # 4. Stress Level (Simulated Scale 0-10)
    stress_raw = np.sqrt(np.mean(raw_data**2, axis=1)) 
    stress_level = ((stress_raw - stress_raw.min()) / (stress_raw.max() - stress_raw.min())) * 10
    
    processed_df = pd.DataFrame({
        'heart_rate': heart_rate,
        'hrv': hrv,
        'motion': motion,
        'stress_level': stress_level,
        'prediction': df['Label']
    })
    
    return processed_df

def train_and_compare():
    dataset_dir = "dataset-pd"
    df_raw = load_and_combine_data(dataset_dir)
    
    if df_raw is None:
        return
    
    df = preprocess_pd_data(df_raw)
    
    # Split features and target
    X = df[['heart_rate', 'hrv', 'motion', 'stress_level']]
    y = df['prediction']
    
    # Same train-test split for both (80/20)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("\n--- Model Comparison Analysis ---\n")
    
    # 1. Random Forest Classifier
    print("Training Random Forest Classifier...")
    rf_model = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)
    rf_model.fit(X_train, y_train)
    rf_pred = rf_model.predict(X_test)
    rf_acc = accuracy_score(y_test, rf_pred)
    
    # 2. Support Vector Machine (SVM)
    # Using a subset if dataset is large to maintain performance (SVM is O(n^2))
    print("Training Support Vector Machine (SVM)...")
    if len(X_train) > 10000:
        print(f"Warning: Large dataset detected ({len(X_train)} rows). Subsetting for SVM training...")
        subset_idx = np.random.choice(len(X_train), 5000, replace=False)
        X_train_svc = X_train.iloc[subset_idx]
        y_train_svc = y_train.iloc[subset_idx]
    else:
        X_train_svc, y_train_svc = X_train, y_train
        
    svc_model = SVC(kernel='rbf', probability=True, random_state=42)
    svc_model.fit(X_train_svc, y_train_svc)
    svc_pred = svc_model.predict(X_test)
    svc_acc = accuracy_score(y_test, svc_pred)
    
    # Comparative Evaluation
    print("\n" + "="*40)
    print(f" Random Forest Accuracy: {rf_acc*100:.2f}%")
    print(f" SVM Accuracy:           {svc_acc*100:.2f}%")
    print("="*40 + "\n")
    
    print("Random Forest Classification Report:")
    print(classification_report(y_test, rf_pred))
    
    print("\nSVM Classification Report:")
    print(classification_report(y_test, svc_pred))
    
    # Saving Both Models for Frontend Comparison
    print(f"Saving Random Forest model as 'model.pkl'...")
    joblib.dump(rf_model, 'model.pkl')
    
    print(f"Saving SVM model as 'svm_model.pkl'...")
    joblib.dump(svc_model, 'svm_model.pkl')
    
    # Best Model Status for Logs
    if rf_acc >= svc_acc:
        print(f"Result: Random Forest outperformed SVM ({rf_acc*100:.2f}% vs {svc_acc*100:.2f}%)")
    else:
        print(f"Result: SVM outperformed Random Forest ({svc_acc*100:.2f}% vs {rf_acc*100:.2f}%)")
        
    print("\nModels saved successfully.")

if __name__ == "__main__":
    # Ensure current directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    train_and_compare()
