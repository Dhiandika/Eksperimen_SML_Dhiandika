"""
Module: automate_Dhiandika.py
Author: I Putu Dhiandika Aditya Permana (username: npemburu6)
Description: Automated Preprocessing Pipeline for Heart Disease Dataset.
             This script converts raw data into scaled and splitted train/test sets,
             ensuring a clean, ready-to-train dataset for MLflow.
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_data(file_path):
    """Loads raw dataset from CSV file."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Raw dataset file not found at: {file_path}")
    print(f"Loading data from {file_path}...")
    return pd.read_csv(file_path)

def clean_data(df):
    """Cleans data by removing duplicate entries."""
    initial_shape = df.shape
    df_cleaned = df.drop_duplicates()
    duplicates_removed = initial_shape[0] - df_cleaned.shape[0]
    print(f"Duplicates removed: {duplicates_removed}. New shape: {df_cleaned.shape}")
    return df_cleaned

def preprocess_data(df):
    """
    Splits features and target, standardizes continuous features,
    and splits into stratified train/test sets (80:20).
    """
    # 1. Separating features and target
    X = df.drop('target', axis=1)
    y = df['target']
    
    # 2. Standardizing continuous numeric features
    continuous_features = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
    scaler = StandardScaler()
    
    X_scaled = X.copy()
    X_scaled[continuous_features] = scaler.fit_transform(X[continuous_features])
    
    # 3. Stratified Train-Test Split (80:20)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Features standardized.")
    print(f"Data splitted: Train size = {X_train.shape[0]}, Test size = {X_test.shape[0]}")
    return X_train, X_test, y_train, y_test, X_scaled, y

def save_data(X_train, X_test, y_train, y_test, X_scaled, y, output_dir):
    """Saves the preprocessed data to CSV files in the designated directory."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Concatenate features and targets
    train_df = pd.concat([X_train, y_train], axis=1)
    test_df = pd.concat([X_test, y_test], axis=1)
    preprocessed_df = pd.concat([X_scaled, y], axis=1)
    
    # Paths
    train_path = os.path.join(output_dir, "heart-disease_train.csv")
    test_path = os.path.join(output_dir, "heart-disease_test.csv")
    preprocessed_path = os.path.join(output_dir, "heart-disease_preprocessed.csv")
    
    # Save
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    preprocessed_df.to_csv(preprocessed_path, index=False)
    
    print(f"Preprocessed datasets saved to {output_dir}:")
    print(f"  - Train: {train_path}")
    print(f"  - Test: {test_path}")
    print(f"  - Full Preprocessed: {preprocessed_path}")

def run_preprocessing_pipeline(raw_file_path, output_dir):
    """Runs the entire preprocessing pipeline from raw load to storage."""
    print("=== STARTING AUTOMATED PREPROCESSING PIPELINE ===")
    df = load_data(raw_file_path)
    df_cleaned = clean_data(df)
    X_train, X_test, y_train, y_test, X_scaled, y = preprocess_data(df_cleaned)
    save_data(X_train, X_test, y_train, y_test, X_scaled, y, output_dir)
    print("=== PIPELINE COMPLETED SUCCESSFULLY ===\n")

if __name__ == "__main__":
    # Relative paths for execution
    script_dir = os.path.dirname(os.path.abspath(__file__))
    raw_path = os.path.abspath(os.path.join(script_dir, "..", "namadataset_raw", "heart-disease.csv"))
    out_dir = os.path.abspath(os.path.join(script_dir, "namadataset_preprocessing"))
    
    run_preprocessing_pipeline(raw_path, out_dir)
