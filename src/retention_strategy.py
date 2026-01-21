"""
retention_strategy.py

Generates personalized retention action plans based on employee attrition risk 
and feature importance analysis.
"""

from dataclasses import dataclass, asdict
from typing import Optional, List, Dict, Any, Union, Tuple
import json
import re


@dataclass
class RetentionAction:
    """Represents a single retention action recommendation."""
    action_id: str
    title: str
    description: str
    priority: int  # 1 = highest priority
    cost_tier: str  # "LOW", "MEDIUM", "HIGH"
    expected_effect: str
    triggered_by: List[str]
    rationale: str


class RetentionRecommender:
    """
    Recommends retention strategies based on attrition risk and feature drivers.
    """
    
    # Default rule set for common attrition patterns
    DEFAULT_RULES = [
        {
            "action_id": "overtime_reduction",
            "title": "Overtime Workload Review",
            "description": "Conduct immediate workload assessment and redistribute tasks or hire additional support",
            "priority": 1,
            "cost_tier": "MEDIUM",
            "expected_effect": "Reduces burnout and improves work-life balance",
            "triggers": ["OverTime_Yes"],
            "rationale": "Excessive overtime is a strong predictor of attrition and burnout"
        },
        {
            "action_id": "career_progression",
            "title": "Career Development Discussion",
            "description": "Schedule career progression meeting to discuss promotion timeline and growth opportunities",
            "priority": 1,
            "cost_tier": "LOW",
            "expected_effect": "Clarifies career path and demonstrates investment in employee growth",
            "triggers": [{"feature": "YearsSinceLastPromotion", "op": ">=", "value": 3}],
            "rationale": "Lack of career advancement opportunities drives employee departure"
        },
        {
            "action_id": "compensation_review",
            "title": "Compensation Benchmarking",
            "description": "Review salary against market rates and consider adjustment or bonus",
            "priority": 1,
            "cost_tier": "HIGH",
            "expected_effect": "Ensures competitive compensation and demonstrates recognition of value",
            "triggers": [{"feature": "MonthlyIncome", "op": "<", "value": 5000}],
            "rationale": "Below-market compensation is a primary driver of voluntary turnover"
        },
        {
            "action_id": "flexible_work",
            "title": "Flexible/Hybrid Work Arrangement",
            "description": "Offer remote work options or flexible scheduling to reduce commute burden",
            "priority": 2,
            "cost_tier": "LOW",
            "expected_effect": "Improves work-life balance and reduces commute stress",
            "triggers": [{"feature": "DistanceFromHome", "op": ">=", "value": 15}],
            "rationale": "Long commutes significantly impact job satisfaction and retention"
        },
        {
            "action_id": "travel_reduction",
            "title": "Business Travel Optimization",
            "description": "Review travel requirements and explore virtual alternatives where possible",
            "priority": 2,
            "cost_tier": "LOW",
            "expected_effect": "Reduces travel fatigue and time away from family",
            "triggers": ["BusinessTravel_Travel_Frequently"],
            "rationale": "Frequent travel creates work-life imbalance and family stress"
        },
        {
            "action_id": "manager_coaching",
            "title": "Manager 1:1 and Role Redesign",
            "description": "Facilitate deep conversation with manager about job satisfaction and potential role adjustments",
            "priority": 1,
            "cost_tier": "LOW",
            "expected_effect": "Addresses underlying dissatisfaction and explores role fit improvements",
            "triggers": [
                {"feature": "JobSatisfaction", "op": "<=", "value": 2},
                {"feature": "EnvironmentSatisfaction", "op": "<=", "value": 2},
                {"feature": "RelationshipSatisfaction", "op": "<=", "value": 2}
            ],
            "rationale": "Low satisfaction scores indicate misalignment that needs immediate attention"
        },
        {
            "action_id": "training_development",
            "title": "Training and Skill Development Program",
            "description": "Enroll in relevant training programs and certifications to enhance skills",
            "priority": 2,
            "cost_tier": "MEDIUM",
            "expected_effect": "Increases engagement and prepares for future opportunities",
            "triggers": [{"feature": "TrainingTimesLastYear", "op": "<=", "value": 2}],
            "rationale": "Investment in employee development increases loyalty and job satisfaction"
        },
        {
            "action_id": "retention_bonus",
            "title": "Retention Bonus Package",
            "description": "Offer retention bonus tied to staying 12-24 months with performance milestones",
            "priority": 2,
            "cost_tier": "HIGH",
            "expected_effect": "Provides financial incentive to remain and demonstrates value",
            "triggers": [{"feature": "YearsAtCompany", "op": ">=", "value": 5}],
            "rationale": "Financial incentives can bridge gap while addressing underlying issues"
        },
        {
            "action_id": "work_life_support",
            "title": "Work-Life Balance Initiative",
            "description": "Implement no-meeting days, core hours flexibility, and wellness programs",
            "priority": 3,
            "cost_tier": "LOW",
            "expected_effect": "Improves overall well-being and job satisfaction",
            "triggers": [
                {"feature": "WorkLifeBalance", "op": "<=", "value": 2},
                "OverTime_Yes"
            ],
            "rationale": "Poor work-life balance compounds other stress factors"
        },
        {
            "action_id": "team_transfer",
            "title": "Internal Transfer Opportunity",
            "description": "Explore lateral moves to different teams, departments, or roles within organization",
            "priority": 3,
            "cost_tier": "LOW",
            "expected_effect": "Provides fresh challenges and addresses role stagnation",
            "triggers": [{"feature": "YearsInCurrentRole", "op": ">=", "value": 4}],
            "rationale": "Internal mobility can renew engagement without losing talent"
        },
        {
            "action_id": "recognition_program",
            "title": "Recognition and Rewards Enhancement",
            "description": "Increase visibility of achievements through awards, public recognition, and spot bonuses",
            "priority": 3,
            "cost_tier": "LOW",
            "expected_effect": "Boosts morale and demonstrates appreciation for contributions",
            "triggers": [{"feature": "PerformanceRating", "op": ">=", "value": 3}],
            "rationale": "Recognition gaps can make high performers feel undervalued"
        },
        {
            "action_id": "tenure_retention",
            "title": "Long-Tenure Recognition Program",
            "description": "Create special recognition and benefits for employees with significant tenure",
            "priority": 3,
            "cost_tier": "MEDIUM",
            "expected_effect": "Reinforces value of loyalty and long-term commitment",
            "triggers": [{"feature": "YearsAtCompany", "op": ">=", "value": 8}],
            "rationale": "Experienced employees need acknowledgment of their organizational knowledge"
        }
    ]
    
    def __init__(self, rules: Optional[List[Dict[str, Any]]] = None):
        """
        Initialize the retention recommender.
        
        Args:
            rules: Custom rules list. If None, uses DEFAULT_RULES.
        """
        self.rules = rules if rules is not None else self.DEFAULT_RULES
    
    def recommend(
        self,
        features: Dict[str, Any],
        risk_score: float,
        top_drivers: List[Dict[str, Any]],
        max_actions: int = 5
    ) -> Dict[str, Any]:
        """
        Generate retention recommendations.
        
        Args:
            features: Employee feature dictionary
            risk_score: Attrition probability (0.0 to 1.0)
            top_drivers: List of dicts with 'feature', 'impact', 'direction' keys
            max_actions: Maximum number of actions to return
            
        Returns:
            Dictionary with risk_score, risk_level, actions, and summary
        """
        # Determine risk level
        risk_level = self._classify_risk(risk_score)
        
        # Extract driver feature names
        driver_features = [d.get('feature', '') for d in top_drivers]
        
        # Score and select actions
        scored_actions = []
        seen_action_ids = set()
        
        for rule in self.rules:
            action_id = rule.get('action_id')
            
            # Skip duplicates
            if action_id in seen_action_ids:
                continue
            
            # Check if this rule's triggers match any drivers AND feature evidence exists
            triggers = rule.get('triggers', [])
            
            # Step 1: Check if at least one trigger matches a driver
            driver_matched = False
            for trigger in triggers:
                trigger_feature = self._extract_trigger_feature(trigger)
                for driver_feature in driver_features:
                    if self._matches_driver(trigger_feature, driver_feature):
                        driver_matched = True
                        break
                if driver_matched:
                    break
            
            # Skip if no driver match
            if not driver_matched:
                continue
            
            # Step 2: Check if at least one trigger is satisfied by actual feature values
            satisfied_triggers = []
            for trigger in triggers:
                satisfied, feature_name = self._trigger_satisfied(trigger, features)
                if satisfied and feature_name:
                    satisfied_triggers.append(feature_name)
            
            # Skip if no trigger satisfied
            if not satisfied_triggers:
                continue
            
            # Both conditions met: create action
            # Remove duplicates from triggered_by
            unique_triggers = list(dict.fromkeys(satisfied_triggers))
            
            action = RetentionAction(
                action_id=action_id,
                title=rule.get('title', ''),
                description=rule.get('description', ''),
                priority=rule.get('priority', 999),
                cost_tier=rule.get('cost_tier', 'MEDIUM'),
                expected_effect=rule.get('expected_effect', ''),
                triggered_by=unique_triggers,
                rationale=rule.get('rationale', '')
            )
            
            scored_actions.append({
                'action': action,
                'match_count': len(unique_triggers),
                'priority': action.priority
            })
            seen_action_ids.add(action_id)
        
        # Sort by priority (lower is better), then by match_count (higher is better)
        scored_actions.sort(key=lambda x: (x['priority'], -x['match_count']))
        
        # Take top max_actions
        selected_actions = [sa['action'] for sa in scored_actions[:max_actions]]
        
        # Generate summary
        summary = self._generate_summary(risk_level, len(selected_actions), top_drivers)
        
        return {
            'risk_score': risk_score,
            'risk_level': risk_level,
            'actions': [self._to_action_dict(a) for a in selected_actions],
            'summary': summary
        }
    
    def _classify_risk(self, risk_score: float) -> str:
        """Classify risk level based on score."""
        if risk_score >= 0.70:
            return "HIGH"
        elif risk_score >= 0.40:
            return "MEDIUM"
        else:
            return "LOW"
    
    def _safe_get(self, features: Dict[str, Any], key: str, default=None) -> Any:
        """Safely get a feature value."""
        return features.get(key, default)
    
    def _normalize_feature_name(self, name: str) -> str:
        """
        Normalize feature name for comparison.
        - Lowercase
        - Replace spaces/hyphens with underscores
        - Remove non-alphanumeric except underscores
        """
        normalized = name.lower()
        normalized = normalized.replace(' ', '_').replace('-', '_')
        normalized = re.sub(r'[^a-z0-9_]', '', normalized)
        return normalized
    
    def _matches_driver(self, rule_feature_pattern: str, driver_feature_name: str) -> bool:
        """
        Check if a rule's feature pattern matches a driver feature name.
        
        Supports:
        - Exact match after normalization
        - Prefix match (pattern is prefix of driver)
        - Driver is prefix of pattern (for raw categorical matching)
        """
        pattern_norm = self._normalize_feature_name(rule_feature_pattern)
        driver_norm = self._normalize_feature_name(driver_feature_name)
        
        # Exact match
        if pattern_norm == driver_norm:
            return True
        
        # Prefix match: driver starts with pattern
        # e.g., "overtime" matches "overtime_yes"
        if driver_norm.startswith(pattern_norm + '_') or driver_norm.startswith(pattern_norm):
            return True
        
        # Reverse prefix: pattern starts with driver
        # e.g., "overtime_yes" pattern matches "overtime" driver
        if pattern_norm.startswith(driver_norm + '_') or pattern_norm.startswith(driver_norm):
            return True
        
        return False
    
    def _extract_trigger_feature(self, trigger: Union[str, Dict[str, Any]]) -> str:
        """Extract the feature name from a trigger (string or dict)."""
        if isinstance(trigger, str):
            return trigger
        elif isinstance(trigger, dict):
            return trigger.get('feature', '')
        return ''
    
    def _trigger_satisfied(self, trigger: Union[str, Dict[str, Any]], features: Dict[str, Any]) -> Tuple[bool, str]:
        """
        Check if a trigger is satisfied by feature values.
        
        Args:
            trigger: Either a string pattern or dict with feature/op/value
            features: Employee feature dictionary
            
        Returns:
            (satisfied: bool, feature_name: str)
            feature_name is the actual feature that triggered (for triggered_by list)
        """
        if isinstance(trigger, str):
            # Boolean/categorical trigger
            return self._check_boolean_trigger(trigger, features)
        elif isinstance(trigger, dict):
            # Numeric threshold trigger
            return self._check_numeric_trigger(trigger, features)
        return False, ''
    
    def _check_boolean_trigger(self, pattern: str, features: Dict[str, Any]) -> Tuple[bool, str]:
        """
        Check boolean/categorical trigger.
        
        Handles:
        - One-hot encoded: OverTime_Yes == 1
        - Raw categorical: OverTime == "Yes"
        - IBM HR specific mappings
        """
        pattern_norm = self._normalize_feature_name(pattern)
        
        # Check all features for matches
        for feature_key, feature_value in features.items():
            feature_norm = self._normalize_feature_name(feature_key)
            
            # Exact match with value == 1
            if feature_norm == pattern_norm and feature_value == 1:
                return True, feature_key
            
            # Check for raw categorical equivalents
            # Pattern: "OverTime_Yes" -> check if OverTime == "Yes"
            if '_' in pattern_norm:
                parts = pattern_norm.split('_', 1)
                base_feature = parts[0]
                expected_value = parts[1] if len(parts) > 1 else ''
                
                if feature_norm == base_feature:
                    # Normalize feature value for comparison
                    value_norm = self._normalize_feature_name(str(feature_value))
                    if value_norm == expected_value:
                        return True, feature_key
            
            # Reverse check: pattern is "OverTime", feature is OverTime_Yes == 1
            if feature_norm.startswith(pattern_norm + '_') and feature_value == 1:
                return True, feature_key
        
        # Special IBM HR raw column checks
        # OverTime: "Yes" / "No"
        if 'overtime' in pattern_norm:
            overtime_val = self._safe_get(features, 'OverTime')
            if overtime_val == "Yes" or overtime_val == 1:
                if 'yes' in pattern_norm or pattern_norm == 'overtime':
                    return True, 'OverTime'
        
        # BusinessTravel: "Travel_Rarely", "Travel_Frequently", "Non-Travel"
        if 'businesstravel' in pattern_norm or 'travel' in pattern_norm:
            travel_val = self._safe_get(features, 'BusinessTravel', '')
            travel_norm = self._normalize_feature_name(str(travel_val))
            
            if 'frequently' in pattern_norm and 'frequently' in travel_norm:
                return True, 'BusinessTravel'
            if 'rarely' in pattern_norm and 'rarely' in travel_norm:
                return True, 'BusinessTravel'
            if 'non' in pattern_norm and 'non' in travel_norm:
                return True, 'BusinessTravel'
        
        return False, ''
    
    def _check_numeric_trigger(self, trigger: Dict[str, Any], features: Dict[str, Any]) -> Tuple[bool, str]:
        """
        Check numeric threshold trigger.
        
        Args:
            trigger: Dict with 'feature', 'op', 'value' keys
            features: Employee feature dictionary
            
        Returns:
            (satisfied: bool, feature_name: str)
        """
        feature_name = trigger.get('feature', '')
        op = trigger.get('op', '')
        threshold = trigger.get('value')
        
        if not feature_name or not op or threshold is None:
            return False, ''
        
        # Get feature value
        feature_value = self._safe_get(features, feature_name)
        
        if feature_value is None:
            return False, ''
        
        # Try to convert to numeric
        try:
            feature_value = float(feature_value)
            threshold = float(threshold)
        except (ValueError, TypeError):
            return False, ''
        
        # Evaluate condition
        satisfied = False
        if op == '>=':
            satisfied = feature_value >= threshold
        elif op == '>':
            satisfied = feature_value > threshold
        elif op == '<=':
            satisfied = feature_value <= threshold
        elif op == '<':
            satisfied = feature_value < threshold
        elif op == '==':
            satisfied = feature_value == threshold
        elif op == '!=':
            satisfied = feature_value != threshold
        
        return satisfied, feature_name if satisfied else ''
    
    def _to_action_dict(self, action: RetentionAction) -> Dict[str, Any]:
        """Convert RetentionAction to dictionary."""
        return asdict(action)
    
    def _generate_summary(
        self,
        risk_level: str,
        num_actions: int,
        top_drivers: List[Dict[str, Any]]
    ) -> str:
        """Generate a summary of the retention plan."""
        if num_actions == 0:
            return f"{risk_level} attrition risk detected. No specific retention actions matched current feature profile."
        
        if risk_level == "HIGH":
            urgency = "immediate"
        elif risk_level == "MEDIUM":
            urgency = "prompt"
        else:
            urgency = "proactive"
        
        driver_summary = ""
        if top_drivers:
            top_feature = top_drivers[0].get('feature', 'unknown')
            driver_summary = f" Primary concern: {top_feature}."
        
        action_text = "retention strategy" if num_actions == 1 else "retention strategies"
        
        return (
            f"{risk_level} attrition risk detected - {urgency} action recommended. "
            f"{num_actions} {action_text} identified.{driver_summary}"
        )


# Demo usage
if __name__ == "__main__":
    # Example employee features with BOTH raw and one-hot encoded columns
    sample_features = {
        # Demographics
        "Age": 35,
        "MonthlyIncome": 4500,
        "YearsAtCompany": 3,
        "YearsSinceLastPromotion": 4,
        "YearsInCurrentRole": 3,
        "DistanceFromHome": 25,
        "TrainingTimesLastYear": 1,
        
        # Raw categorical columns (IBM HR format)
        "OverTime": "Yes",
        "BusinessTravel": "Travel_Frequently",
        "JobRole": "Sales Executive",
        "Department": "Sales",
        
        # One-hot encoded versions (as would come from preprocessing)
        "OverTime_Yes": 1,
        "OverTime_No": 0,
        "BusinessTravel_Travel_Frequently": 1,
        "BusinessTravel_Travel_Rarely": 0,
        "BusinessTravel_Non-Travel": 0,
        
        # Satisfaction scores
        "JobSatisfaction": 2,
        "EnvironmentSatisfaction": 3,
        "WorkLifeBalance": 2,
        "RelationshipSatisfaction": 3,
        "PerformanceRating": 3
    }
    
    # Example attrition risk score from model
    risk_score = 0.78
    
    # Example top drivers from explainability module
    top_drivers = [
        {"feature": "OverTime_Yes", "impact": 0.23, "direction": "increases"},
        {"feature": "YearsSinceLastPromotion", "impact": 0.18, "direction": "increases"},
        {"feature": "MonthlyIncome", "impact": 0.15, "direction": "decreases"},
        {"feature": "DistanceFromHome", "impact": 0.12, "direction": "increases"},
        {"feature": "BusinessTravel_Travel_Frequently", "impact": 0.10, "direction": "increases"}
    ]
    
    # Create recommender and generate plan
    recommender = RetentionRecommender()
    retention_plan = recommender.recommend(
        features=sample_features,
        risk_score=risk_score,
        top_drivers=top_drivers,
        max_actions=5
    )
    
    # Pretty print the results
    print("=" * 80)
    print("EMPLOYEE RETENTION STRATEGY REPORT")
    print("=" * 80)
    print(json.dumps(retention_plan, indent=2))
    print("=" * 80)
    
    # Test with raw-only features
    print("\n" + "=" * 80)
    print("TEST WITH RAW CATEGORICAL FEATURES ONLY")
    print("=" * 80)
    
    raw_features = {
        "Age": 42,
        "MonthlyIncome": 3200,
        "YearsAtCompany": 8,
        "YearsSinceLastPromotion": 5,
        "DistanceFromHome": 20,
        "OverTime": "Yes",
        "BusinessTravel": "Travel_Rarely",
        "JobSatisfaction": 1,
        "WorkLifeBalance": 1
    }
    
    raw_drivers = [
        {"feature": "JobSatisfaction", "impact": 0.25, "direction": "decreases"},
        {"feature": "YearsSinceLastPromotion", "impact": 0.20, "direction": "increases"},
        {"feature": "OverTime", "impact": 0.18, "direction": "increases"}
    ]
    
    raw_plan = recommender.recommend(
        features=raw_features,
        risk_score=0.82,
        top_drivers=raw_drivers,
        max_actions=5
    )
    
    print(json.dumps(raw_plan, indent=2))
    print("=" * 80)