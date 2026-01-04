"""
Main pipeline script for employee attrition prediction project.

This script orchestrates the complete end-to-end machine learning pipeline
from data loading through model evaluation and explainability analysis.
"""

import os
import pickle
from sklearn.model_selection import train_test_split

from src.data_loader import load_dataset
from src.preprocessing import preprocess_data
from src.feature_engineering import engineer_features
from src.model_training import train_models
from src.model_evaluation import evaluate_models
from src.model_explainability import get_feature_importance


def main():
    """
    Execute the complete machine learning pipeline.
    
    Pipeline stages:
    1. Load dataset
    2. Train-test split (on raw data)
    3. Preprocess data (fit on train, transform on test)
    4. Feature engineering
    5. Train models
    6. Evaluate models
    7. Extract feature importance
    8. Save results
    """
    print("Starting employee attrition prediction pipeline...")
    
    # Step 1: Load dataset
    print("\n[1/7] Loading dataset...")
    dataset_path = "data/raw/employee_attrition.csv"
    df = load_dataset(dataset_path)
    print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    
    # Step 2: Train-test split on RAW data
    print("\n[2/7] Splitting raw data into train and test sets...")
    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df['Attrition']
    )
    print(f"Train set: {train_df.shape[0]} samples")
    print(f"Test set: {test_df.shape[0]} samples")
    
    # Step 3: Preprocess training data (fit preprocessor)
    print("\n[3/7] Preprocessing training data...")
    X_train, y_train, preprocessor = preprocess_data(train_df)
    print(f"Training data preprocessed: X shape = {X_train.shape}, y shape = {y_train.shape}")
    
    # Step 4: Preprocess test data (use fitted preprocessor - no data leakage)
    print("\n[4/7] Preprocessing test data...")
    X_test, y_test, _ = preprocess_data(test_df, preprocessor=preprocessor)
    print(f"Test data preprocessed: X shape = {X_test.shape}, y shape = {y_test.shape}")
    
    # Step 5: Feature engineering
    print("\n[5/7] Engineering features...")
    X_train = engineer_features(X_train)
    X_test = engineer_features(X_test)
    print(f"Feature engineering complete")
    
    # Step 6: Train models
    print("\n[6/7] Training models...")
    trained_models = train_models(X_train, y_train)
    print(f"Models trained: {list(trained_models.keys())}")
    
    # Step 7: Evaluate models
    print("\n[7/7] Evaluating models...")
    evaluation_metrics = evaluate_models(trained_models, X_test, y_test)
    print("Model evaluation complete")
    
    # Step 8: Extract feature importance
    print("\n[8/7] Extracting feature importance...")
    feature_importance = get_feature_importance(trained_models)
    print("Feature importance extracted")
    
    # Save models and preprocessor
    print("\nSaving trained models and preprocessor...")
    os.makedirs("models", exist_ok=True)
    for model_name, model in trained_models.items():
        model_path = f"models/{model_name}.pkl"
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)
        print(f"Saved: {model_path}")
    
    # Save preprocessor for future use
    preprocessor_path = "models/preprocessor.pkl"
    with open(preprocessor_path, 'wb') as f:
        pickle.dump(preprocessor, f)
    print(f"Saved: {preprocessor_path}")
    
    # Save evaluation metrics
    print("\nSaving evaluation metrics...")
    os.makedirs("reports", exist_ok=True)
    metrics_path = "reports/metrics.txt"
    with open(metrics_path, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("EMPLOYEE ATTRITION PREDICTION - MODEL EVALUATION RESULTS\n")
        f.write("=" * 60 + "\n\n")
        
        for model_name, metrics in evaluation_metrics.items():
            f.write(f"\nModel: {model_name.upper()}\n")
            f.write("-" * 60 + "\n")
            f.write(f"Accuracy:  {metrics['accuracy']:.4f}\n")
            f.write(f"Precision: {metrics['precision']:.4f}\n")
            f.write(f"Recall:    {metrics['recall']:.4f}\n")
            f.write(f"F1-Score:  {metrics['f1_score']:.4f}\n")
            f.write(f"\nConfusion Matrix:\n{metrics['confusion_matrix']}\n")
            f.write("\n")
    
    print(f"Metrics saved: {metrics_path}")
    
    # Display summary
    print("\n" + "=" * 60)
    print("PIPELINE EXECUTION COMPLETE")
    print("=" * 60)
    print("\nModel Performance Summary:")
    for model_name, metrics in evaluation_metrics.items():
        print(f"\n{model_name}:")
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1-Score:  {metrics['f1_score']:.4f}")
    
    print("\nAll results saved to:")
    print("  - models/")
    print("  - reports/metrics.txt")
    print("\nPipeline finished successfully!")


if __name__ == "__main__":
    main()