"""
Main pipeline script for employee attrition prediction project.

This script orchestrates the complete end-to-end machine learning pipeline
from data loading through model evaluation and explainability analysis.
"""

import os
import pickle
import time
from sklearn.model_selection import train_test_split

from src.data_loader import load_dataset
from src.preprocessing import preprocess_data
from src.feature_engineering import engineer_features
from src.model_training import train_models
from src.model_evaluation import evaluate_models
from src.model_explainability import get_feature_importance
from src.llm_reporter import GeminiRetentionReporter
from src.utils import clean_feature_keys
from dotenv import load_dotenv

load_dotenv()


def get_feature_names_from_preprocessor(preprocessor):
    """
    Extract feature names from a preprocessor object.
    
    Args:
        preprocessor: A fitted preprocessing object with get_feature_names_out method
        
    Returns:
        List of feature names, or None if an exception occurs
    """
    try:
        return list(preprocessor.get_feature_names_out())
    except Exception:
        return None


def strip_prefix(name):
    """Remove transformer prefix from feature name (e.g., 'num__Age' -> 'Age')."""
    return name.split("__", 1)[1] if "__" in name else name


def compute_top_drivers_from_model(model, X_test_row, feature_names, top_n=8):
    """
    Compute top drivers using logistic regression model coefficients.
    
    For a given employee row, compute feature contribution = coef[i] * x[i].
    Select top N by absolute contribution.
    
    Args:
        model: Fitted logistic regression model with coef_ attribute
        X_test_row: Numpy array of features for one employee
        feature_names: List of feature names in same order as X_test
        top_n: Number of top drivers to return
        
    Returns:
        List of driver dicts with feature, impact, direction, contribution, value
    """
    import numpy as np
    
    if not hasattr(model, 'coef_'):
        return []
    
    coef = model.coef_[0]
    contributions = coef * X_test_row
    
    abs_contributions = np.abs(contributions)
    top_indices = np.argsort(abs_contributions)[::-1][:top_n]
    
    drivers = []
    top_contributions = contributions[top_indices]
    sum_abs_contributions = np.sum(np.abs(top_contributions))
    
    if sum_abs_contributions == 0:
        sum_abs_contributions = 1
    
    for idx in top_indices:
        feature = feature_names[idx] if idx < len(feature_names) else f"f{idx}"
        contribution = contributions[idx]
        value = float(X_test_row[idx])
        direction = "increases" if contribution > 0 else "decreases"
        impact = abs(contribution) / sum_abs_contributions
        
        drivers.append({
            "feature": feature,
            "impact": impact,
            "direction": direction,
            "contribution": float(contribution),
            "value": value
        })
    
    return drivers


# Configuration
TOP_K_REPORTS = 1
print("[DEBUG] Using TOP_K_REPORTS=1 to avoid Gemini rate limits during testing")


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
    9. Generate retention reports for high-risk employees
    """
    print("Starting employee attrition prediction pipeline...")
    
    # Step 1: Load dataset
    print("\n[1/8] Loading dataset...")
    dataset_path = "data/raw/employee_attrition.csv"
    df = load_dataset(dataset_path)
    print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    
    # Step 2: Train-test split on RAW data
    print("\n[2/8] Splitting raw data into train and test sets...")
    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df['Attrition']
    )
    print(f"Train set: {train_df.shape[0]} samples")
    print(f"Test set: {test_df.shape[0]} samples")
    
    # Step 3: Preprocess training data (fit preprocessor)
    print("\n[3/8] Preprocessing training data...")
    X_train, y_train, preprocessor = preprocess_data(train_df)
    print(f"Training data preprocessed: X shape = {X_train.shape}, y shape = {y_train.shape}")
    
    # Step 4: Preprocess test data (use fitted preprocessor - no data leakage)
    print("\n[4/8] Preprocessing test data...")
    X_test, y_test, _ = preprocess_data(test_df, preprocessor=preprocessor)
    print(f"Test data preprocessed: X shape = {X_test.shape}, y shape = {y_test.shape}")
    
    # Step 5: Feature engineering
    print("\n[5/8] Engineering features...")
    X_train = engineer_features(X_train)
    X_test = engineer_features(X_test)
    print(f"Feature engineering complete")
    
    # Step 6: Train models
    print("\n[6/8] Training models...")
    trained_models = train_models(X_train, y_train)
    print(f"Models trained: {list(trained_models.keys())}")
    
    # Step 7: Evaluate models
    print("\n[7/8] Evaluating models...")
    evaluation_metrics = evaluate_models(trained_models, X_test, y_test)
    print("Model evaluation complete")
    
    # Step 8: Extract feature importance
    print("\n[8/8] Extracting feature importance...")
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
    
    # Step 9: Generate retention reports for high-risk employees
    print("\n" + "=" * 60)
    print("GENERATING RETENTION REPORTS FOR HIGH-RISK EMPLOYEES")
    print("=" * 60)
    
    # Debug: Check GEMINI_API_KEY
    print("[DEBUG] GEMINI_API_KEY loaded?", bool(os.getenv("GEMINI_API_KEY")))
    
    # Select best model based on F1 score
    best_model_name = max(evaluation_metrics, key=lambda k: evaluation_metrics[k]["f1_score"])
    best_model = trained_models[best_model_name]
    print(f"\nBest model: {best_model_name} (F1={evaluation_metrics[best_model_name]['f1_score']:.4f})")
    
    if not hasattr(best_model, 'predict_proba'):
        print("Warning: Best model does not support predict_proba. Skipping report generation.")
    else:
        # Compute attrition risk scores for all test samples
        print(f"\nComputing risk scores for {X_test.shape[0]} test employees...")
        probs = best_model.predict_proba(X_test)[:, 1]
        
        # Select top K highest risk employees
        top_k_indices = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)[:TOP_K_REPORTS]
        print(f"Selected top {TOP_K_REPORTS} highest-risk employees for detailed analysis")
        
        # Get feature names
        feature_order = get_feature_names_from_preprocessor(preprocessor)
        if feature_order is None or len(feature_order) != X_test.shape[1]:
            feature_order = [f"f{i}" for i in range(X_test.shape[1])]
        
        # Create reporter
        reporter = GeminiRetentionReporter(model="gemini-flash-latest", temperature=0.2)
        
        # Create output directory
        os.makedirs("reports/retention_reports", exist_ok=True)
        
        print("\nGenerating detailed retention reports...\n")
        
        for rank, idx in enumerate(top_k_indices, 1):
            # Build employee reference
            if 'EmployeeNumber' in test_df.columns:
                emp_num = int(test_df.iloc[idx]['EmployeeNumber'])
                employee_ref = f"Employee-{emp_num}"
            else:
                employee_ref = f"Employee-{idx}"
            
            # Get raw features
            raw_features = test_df.iloc[idx].to_dict()
            
            # Get risk score
            risk_score = float(probs[idx])
            
            # Determine risk level
            if risk_score >= 0.70:
                risk_level = "HIGH"
            elif risk_score >= 0.40:
                risk_level = "MEDIUM"
            else:
                risk_level = "LOW"
            
            # Compute top drivers
            if best_model_name == "logistic_regression" and hasattr(best_model, 'coef_'):
                top_drivers = compute_top_drivers_from_model(best_model, X_test[idx], feature_order, top_n=8)
            else:
                top_drivers = []
            
            # Strip prefixes from driver feature names
            for driver in top_drivers:
                driver["feature"] = strip_prefix(driver["feature"])
            
            # Create counterfactual stub
            counterfactual = {
                "success": False,
                "changes": [],
                "original_score": risk_score,
                "target_score": 0.40,
                "new_score": risk_score
            }
            
            print(f"[{rank}/{TOP_K_REPORTS}] Generating report for {employee_ref} (risk: {risk_score:.1%})...")
            
            try:
                # Generate markdown report
                markdown = reporter.generate_markdown(
                    employee_ref=employee_ref,
                    risk_score=risk_score,
                    risk_level=risk_level,
                    top_drivers=top_drivers,
                    actions=[],
                    counterfactual=counterfactual,
                    safe_features=raw_features
                )
                
                # Save to file
                safe_filename = employee_ref.replace("/", "-").replace("\\", "-")
                report_path = f"reports/retention_reports/{safe_filename}.md"
                
                with open(report_path, 'w') as f:
                    f.write(markdown)
                
                print(f"  ✓ Saved: {report_path}")
            
            except Exception as e:
                print(f"  ✗ Failed to generate report: {e}")
                import traceback
                traceback.print_exc()
            
            # Rate limit protection
            time.sleep(1.5)
        
        print("\n" + "=" * 60)
        print("RETENTION REPORT GENERATION COMPLETE")
        print("=" * 60)
        print(f"\nGenerated {TOP_K_REPORTS} detailed retention reports")
        print("Reports saved to: reports/retention_reports/")
    
    print("\nPipeline finished successfully!")


if __name__ == "__main__":
    main()