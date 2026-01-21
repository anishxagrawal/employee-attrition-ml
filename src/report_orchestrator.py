"""
report_orchestrator.py

Orchestrates the complete retention analysis workflow:
- Generates retention recommendations
- Computes counterfactual scenarios
- Creates comprehensive Markdown reports
- Saves outputs to disk

NOTE: Ensure src/__init__.py exists so 'from src....' imports work when running from project root.
"""

import os
import json
from pathlib import Path
from typing import Dict, List, Any, Callable, Optional
from dataclasses import asdict

from src.retention_strategy import RetentionRecommender
from src.counterfactual import CounterfactualGenerator
from src.llm_reporter import GeminiRetentionReporter


class RetentionReportOrchestrator:
    """
    Orchestrates end-to-end retention analysis and report generation.
    
    Combines retention strategy, counterfactual analysis, and LLM reporting
    into a single unified workflow.
    """
    
    def __init__(
        self, 
        output_dir: str = "reports/retention_reports",
        feature_bounds: Optional[Dict[str, tuple]] = None
    ):
        """
        Initialize the orchestrator.
        
        Args:
            output_dir: Directory to save reports
            feature_bounds: Optional feature bounds for counterfactual generation
        """
        self.output_dir = output_dir
        self.recommender = RetentionRecommender()
        self.cf_generator = CounterfactualGenerator(feature_bounds=feature_bounds or {})
        self.reporter = GeminiRetentionReporter()
        
        # Ensure output directory exists
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
    
    def run_for_employee(
        self,
        employee_ref: str,
        raw_features: Dict[str, Any],
        model_features: Dict[str, Any],
        risk_score: float,
        top_drivers: List[Dict[str, Any]],
        candidate_cf_features: List[str],
        predict_proba_fn: Optional[Callable[[Dict[str, Any]], float]] = None,
        target: float = 0.40,
        max_actions: int = 5,
        max_cf_changes: int = 3,
        max_cf_trials: int = 200
    ) -> Dict[str, Any]:
        """
        Run complete retention analysis for a single employee.
        
        Args:
            employee_ref: Employee identifier (non-PII reference)
            raw_features: Raw feature dict (IBM HR format)
            model_features: Preprocessed numeric features ready for model
            risk_score: Predicted attrition probability
            top_drivers: Feature importance from explainability module
            candidate_cf_features: Features allowed for counterfactual modification
            predict_proba_fn: Optional function that takes feature dict and returns probability
            target: Target risk threshold for counterfactual
            max_actions: Maximum retention actions to recommend
            max_cf_changes: Maximum feature changes in counterfactual
            max_cf_trials: Maximum model evaluations for counterfactual search
            
        Returns:
            Dict with analysis results and file paths
        """
        # Determine risk level
        risk_level = self._classify_risk(risk_score)
        
        # 1. Generate retention recommendations
        try:
            retention_result = self.recommender.recommend(
                features=model_features,
                risk_score=risk_score,
                top_drivers=top_drivers,
                max_actions=max_actions
            )
        except Exception as e:
            print(f"Warning: Retention recommendation failed: {e}")
            retention_result = {
                "risk_score": risk_score,
                "risk_level": risk_level,
                "actions": [],
                "summary": f"Retention recommendation failed: {str(e)}"
            }
        
        # 2. Generate counterfactual analysis
        if predict_proba_fn is not None:
            try:
                cf_result = self.cf_generator.generate(
                    predict_proba_fn=predict_proba_fn,
                    x=model_features,
                    candidate_features=candidate_cf_features,
                    target=target,
                    max_changes=max_cf_changes,
                    max_trials=max_cf_trials
                )
                counterfactual_dict = asdict(cf_result)
            except Exception as e:
                print(f"Warning: Counterfactual generation failed: {e}")
                counterfactual_dict = {
                    "original_score": risk_score,
                    "target_score": target,
                    "new_score": risk_score,
                    "changes": [],
                    "success": False,
                    "tried": 0,
                    "error": str(e)
                }
        else:
            counterfactual_dict = {
                "original_score": risk_score,
                "target_score": target,
                "new_score": risk_score,
                "changes": [],
                "success": False,
                "tried": 0,
                "reason": "predict_proba_fn not provided"
            }
        
        # 3. Generate LLM report
        try:
            markdown_report = self.reporter.generate_markdown(
                employee_ref=employee_ref,
                risk_score=risk_score,
                risk_level=risk_level,
                top_drivers=top_drivers,
                actions=retention_result.get('actions', []),
                counterfactual=counterfactual_dict,
                safe_features=raw_features  # Reporter will sanitize internally
            )
        except Exception as e:
            print(f"Warning: Report generation failed: {e}")
            markdown_report = self._fallback_simple_report(
                employee_ref, risk_score, risk_level, top_drivers, 
                retention_result, counterfactual_dict
            )
        
        # 4. Save outputs
        markdown_path = self._save_markdown(employee_ref, markdown_report)
        json_path = self._save_json(
            employee_ref=employee_ref,
            risk_score=risk_score,
            risk_level=risk_level,
            top_drivers=top_drivers,
            retention_result=retention_result,
            counterfactual=counterfactual_dict
        )
        
        # 5. Return summary
        return {
            "employee_ref": employee_ref,
            "risk_score": risk_score,
            "risk_level": risk_level,
            "top_drivers": top_drivers,
            "retention_actions": retention_result,
            "counterfactual": counterfactual_dict,
            "markdown_path": markdown_path,
            "json_path": json_path
        }
    
    def _classify_risk(self, risk_score: float) -> str:
        """Classify risk level from score."""
        if risk_score >= 0.70:
            return "HIGH"
        elif risk_score >= 0.40:
            return "MEDIUM"
        else:
            return "LOW"
    
    def _save_markdown(self, employee_ref: str, content: str) -> str:
        """
        Save markdown report to file.
        
        Args:
            employee_ref: Employee identifier
            content: Markdown content
            
        Returns:
            Path to saved file
        """
        # Sanitize employee_ref for filename
        safe_ref = "".join(c if c.isalnum() or c in '-_' else '_' for c in employee_ref)
        filename = f"{safe_ref}.md"
        filepath = os.path.join(self.output_dir, filename)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(content)
        
        return filepath
    
    def _save_json(
        self,
        employee_ref: str,
        risk_score: float,
        risk_level: str,
        top_drivers: List[Dict[str, Any]],
        retention_result: Dict[str, Any],
        counterfactual: Dict[str, Any]
    ) -> str:
        """
        Save structured JSON report.
        
        Args:
            employee_ref: Employee identifier
            risk_score: Attrition probability
            risk_level: Risk classification
            top_drivers: Feature importance list
            retention_result: Retention recommendations
            counterfactual: Counterfactual analysis
            
        Returns:
            Path to saved file
        """
        # Sanitize employee_ref for filename
        safe_ref = "".join(c if c.isalnum() or c in '-_' else '_' for c in employee_ref)
        filename = f"{safe_ref}.json"
        filepath = os.path.join(self.output_dir, filename)
        
        data = {
            "employee_ref": employee_ref,
            "risk_score": risk_score,
            "risk_level": risk_level,
            "top_drivers": top_drivers,
            "retention_analysis": retention_result,
            "counterfactual_analysis": counterfactual
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        return filepath
    
    def _fallback_simple_report(
        self,
        employee_ref: str,
        risk_score: float,
        risk_level: str,
        top_drivers: List[Dict[str, Any]],
        retention_result: Dict[str, Any],
        counterfactual: Dict[str, Any]
    ) -> str:
        """
        Generate a simple fallback report if main report generation fails.
        
        Returns:
            Basic markdown report
        """
        lines = [
            f"# Retention Report: {employee_ref}",
            "",
            f"**Risk Level:** {risk_level} ({risk_score:.1%})",
            "",
            "## Summary",
            "",
            f"Attrition risk analysis completed. Risk score: {risk_score:.1%}",
            "",
            "## Top Drivers",
            ""
        ]
        
        for i, driver in enumerate(top_drivers[:5], 1):
            feature = driver.get('feature', 'Unknown')
            impact = driver.get('impact', 0.0)
            lines.append(f"{i}. {feature} (Impact: {impact:.1%})")
        
        lines.extend(["", "## Retention Actions", ""])
        
        actions = retention_result.get('actions', [])
        if actions:
            for i, action in enumerate(actions[:5], 1):
                title = action.get('title', 'Action')
                lines.append(f"{i}. {title}")
        else:
            lines.append("No actions generated.")
        
        lines.extend(["", "---", "", "*Report generated with fallback template.*"])
        
        return "\n".join(lines)


# Demo usage
if __name__ == "__main__":
    
    print("=" * 80)
    print("RETENTION REPORT ORCHESTRATOR DEMO")
    print("=" * 80)
    print()
    
    # Fake raw features (IBM HR format)
    demo_raw_features = {
        "EmployeeNumber": 2847,  # Will be sanitized out
        "Age": 35,  # Will be sanitized out
        "Gender": "Male",  # Will be sanitized out
        "OverTime": "Yes",
        "BusinessTravel": "Travel_Frequently",
        "JobRole": "Sales Executive",
        "Department": "Sales",
        "MonthlyIncome": 3500,
        "YearsAtCompany": 5,
        "YearsSinceLastPromotion": 4,
        "YearsInCurrentRole": 3,
        "DistanceFromHome": 25,
        "WorkLifeBalance": 2,
        "JobSatisfaction": 2,
        "EnvironmentSatisfaction": 3,
        "JobInvolvement": 3,
        "PerformanceRating": 3,
        "TrainingTimesLastYear": 1
    }
    
    # Model-ready features (after preprocessing)
    demo_model_features = {
        "Age": 35,
        "MonthlyIncome": 3500,
        "YearsAtCompany": 5,
        "YearsSinceLastPromotion": 4,
        "YearsInCurrentRole": 3,
        "DistanceFromHome": 25,
        "OverTime_Yes": 1,
        "OverTime_No": 0,
        "BusinessTravel_Travel_Frequently": 1,
        "BusinessTravel_Travel_Rarely": 0,
        "BusinessTravel_Non-Travel": 0,
        "WorkLifeBalance": 2,
        "JobSatisfaction": 2,
        "EnvironmentSatisfaction": 3,
        "JobInvolvement": 3,
        "PerformanceRating": 3,
        "TrainingTimesLastYear": 1
    }
    
    # Risk prediction
    demo_risk_score = 0.78
    
    # Top drivers from explainability
    demo_top_drivers = [
        {"feature": "OverTime_Yes", "impact": 0.23, "direction": "increases"},
        {"feature": "YearsSinceLastPromotion", "impact": 0.18, "direction": "increases"},
        {"feature": "MonthlyIncome", "impact": 0.15, "direction": "decreases"},
        {"feature": "DistanceFromHome", "impact": 0.12, "direction": "increases"},
        {"feature": "WorkLifeBalance", "impact": 0.10, "direction": "decreases"}
    ]
    
    # Candidate features for counterfactual
    demo_cf_candidates = [
        "MonthlyIncome",
        "YearsSinceLastPromotion",
        "DistanceFromHome",
        "OverTime_Yes",
        "WorkLifeBalance",
        "JobSatisfaction",
        "EnvironmentSatisfaction",
        "JobInvolvement"
    ]
    
    # Feature bounds for realism
    demo_bounds = {
        "MonthlyIncome": (1000, 20000),
        "DistanceFromHome": (1, 30),
        "YearsSinceLastPromotion": (0, 15),
        "WorkLifeBalance": (1, 4),
        "JobSatisfaction": (1, 4),
        "EnvironmentSatisfaction": (1, 4),
        "JobInvolvement": (1, 4)
    }
    
    # Fake predict_proba function for demo
    def fake_predict_proba(features: Dict[str, Any]) -> float:
        """Fake prediction function for demonstration."""
        score = 0.3
        score += features.get('OverTime_Yes', 0) * 0.25
        
        income = features.get('MonthlyIncome', 5000)
        if income < 5000:
            score += 0.15
        
        years_promo = features.get('YearsSinceLastPromotion', 0)
        score += min(years_promo * 0.05, 0.20)
        
        distance = features.get('DistanceFromHome', 0)
        score += min(distance * 0.005, 0.15)
        
        wlb = features.get('WorkLifeBalance', 3)
        if wlb <= 2:
            score += 0.15
        
        job_sat = features.get('JobSatisfaction', 3)
        if job_sat <= 2:
            score += 0.10
        
        return max(0.0, min(1.0, score))
    
    # Create orchestrator
    orchestrator = RetentionReportOrchestrator(
        output_dir="reports/retention_reports",
        feature_bounds=demo_bounds
    )
    
    # Run analysis
    print("Running retention analysis...")
    print()
    
    result = orchestrator.run_for_employee(
        employee_ref="Employee-2847",
        raw_features=demo_raw_features,
        model_features=demo_model_features,
        risk_score=demo_risk_score,
        top_drivers=demo_top_drivers,
        candidate_cf_features=demo_cf_candidates,
        predict_proba_fn=fake_predict_proba,
        target=0.40,
        max_actions=5,
        max_cf_changes=3,
        max_cf_trials=200
    )
    
    # Print results
    print("ANALYSIS COMPLETE")
    print("=" * 80)
    print(f"Employee: {result['employee_ref']}")
    print(f"Risk Score: {result['risk_score']:.1%}")
    print(f"Risk Level: {result['risk_level']}")
    print(f"Actions Generated: {len(result['retention_actions'].get('actions', []))}")
    print(f"Counterfactual Success: {result['counterfactual'].get('success', False)}")
    print()
    print("FILES SAVED:")
    print(f"  Markdown: {result['markdown_path']}")
    print(f"  JSON: {result['json_path']}")
    print("=" * 80)
    
    # Show sample of JSON output
    print()
    print("SAMPLE JSON OUTPUT:")
    print(json.dumps({
        "employee_ref": result['employee_ref'],
        "risk_score": result['risk_score'],
        "risk_level": result['risk_level'],
        "num_actions": len(result['retention_actions'].get('actions', [])),
        "counterfactual_success": result['counterfactual'].get('success', False)
    }, indent=2))
    print()
    print("=" * 80)