import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import warnings

warnings.filterwarnings('ignore')

sns.set_theme(style="whitegrid")

def main():
    print("="*60)
    print(" DIABETES CLASSIFICATION USING NAIVE BAYES ")
    print("="*60)

    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    filename = sys.argv[1] if len(sys.argv) > 1 else 'diabetes.csv'
    
    if os.path.isabs(filename):
        file_path = filename
    else:
        file_path = os.path.join(current_dir, filename)
        
    try:
        df = pd.read_csv(file_path)
        print("\n[INFO] Dataset loaded successfully.")
    except FileNotFoundError:
        print(f"\n[ERROR] The file '{file_path}' was not found.")
        print("Please ensure it is in the same directory as this script.")
        return

    print("\n" + "-"*40)
    print(" 3. Exploratory Data Analysis (EDA) ")
    print("-"*40)
    
    print("\nFirst 5 rows of the dataset:")
    print(df.head())
    
    print(f"\nDataset Shape: {df.shape[0]} rows, {df.shape[1]} columns")
    
    print("\nData Types:")
    print(df.dtypes)
    
    print("\nMissing Values:")
    print(df.isnull().sum())
    
    print("\nSummary Statistics:")
    print(df.describe())
    
    print("\n[INFO] Close the plot window to continue to the next step...")
    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x='diabetes', palette='Set2')
    plt.title("Class Distribution (0: No Diabetes, 1: Diabetes)")
    plt.xlabel("Diabetes Status")
    plt.ylabel("Count")
    plt.show()

    print("[INFO] Close the plot window to continue...")
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    sns.histplot(df['glucose'], kde=True, color='skyblue')
    plt.title("Glucose Distribution")
    
    plt.subplot(1, 2, 2)
    sns.histplot(df['bloodpressure'], kde=True, color='salmon')
    plt.title("Blood Pressure Distribution")
    plt.tight_layout()
    plt.show()

    print("[INFO] Close the plot window to continue...")
    plt.figure(figsize=(6, 5))
    sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt=".2f", vmin=-1, vmax=1)
    plt.title("Correlation Heatmap")
    plt.show()

    print("\n" + "-"*40)
    print(" 4. Data Preprocessing ")
    print("-"*40)
    
    if df.isnull().sum().any():
        print("Handling missing values by dropping rows with missing data...")
        df.dropna(inplace=True)
    else:
        print("No missing values found. Data is clean.")

    X = df[['glucose', 'bloodpressure']]
    y = df['diabetes']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)
    print(f"Data split into 80% training and 20% testing.")
    print(f"Training data shape: {X_train.shape}")
    print(f"Testing data shape: {X_test.shape}")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("Feature scaling applied using StandardScaler.")

    print("\n" + "-"*40)
    print(" 5. Build and Train Naive Bayes Model ")
    print("-"*40)
    nb_classifier = GaussianNB()
    
    nb_classifier.fit(X_train_scaled, y_train)
    print("[INFO] Model trained successfully using GaussianNB.")

    print("\n" + "-"*40)
    print(" 6. Model Evaluation ")
    print("-"*40)
    
    y_pred = nb_classifier.predict(X_test_scaled)
    
    acc_score = accuracy_score(y_test, y_pred)
    print(f"Accuracy Score: {acc_score * 100:.2f}%")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["No Diabetes (0)", "Diabetes (1)"]))

    print("\n" + "-"*40)
    print(" 7. Visualization (Confusion Matrix) ")
    print("-"*40)
    
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=["No Diabetes", "Diabetes"], 
                yticklabels=["No Diabetes", "Diabetes"])
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("Confusion Matrix")
    print("[INFO] Close the plot window to continue...")
    plt.show()

    print("\n" + "-"*40)
    print(" 8. Cross Validation ")
    print("-"*40)
    
    cv_scores = cross_val_score(nb_classifier, scaler.fit_transform(X), y, cv=5)
    print(f"5-Fold Cross Validation Scores: {cv_scores}")
    print(f"Mean Cross-Validation Accuracy: {cv_scores.mean() * 100:.2f}%")

    print("\n" + "-"*40)
    print(" 9. Prediction Section ")
    print("-"*40)
    print("Let's predict the diabetes status for a new patient.")
    
    try:
        glucose_val = float(input("Enter Glucose value (e.g., 45): "))
        bp_val = float(input("Enter Blood Pressure value (e.g., 80): "))
        
        new_patient_data = pd.DataFrame([[glucose_val, bp_val]], columns=['glucose', 'bloodpressure'])
        new_patient_scaled = scaler.transform(new_patient_data)
        
        prediction = nb_classifier.predict(new_patient_scaled)
        
        print("\n--- Prediction Result ---")
        if prediction[0] == 1:
            print("=> Patient has Diabetes")
        else:
            print("=> Patient does not have Diabetes")
    except ValueError:
        print("[ERROR] Invalid input. Please enter numerical values.")

if __name__ == "__main__":
    main()
