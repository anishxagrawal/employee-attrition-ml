"""
counterfactuals.py

Generates actionable counterfactual suggestions for reducing employee attrition risk.
Uses greedy local search to find minimal feature changes that lower predicted risk.
"""

from dataclasses import dataclass, asdict
from typing import Callable, Dict, List, Optional, Any, Union
import json
import copy


@dataclass
class CounterfactualChange:
    """Represents a single feature change in a counterfactual scenario."""
    feature: str
    old_value: Union[float, int, str]
    new_value: Union[float, int, str]
    change_type: str  # "increase", "decrease", "set"
    note: str


@dataclass
class CounterfactualResult:
    """Result of counterfactual generation."""
    original_score: float
    target_score: float
    new_score: float
    changes: List[CounterfactualChange]
    success: bool
    tried: int  # number of model evaluations


class CounterfactualGenerator:
    """
    Generates counterfactual explanations for attrition predictions.
    
    Uses greedy local search to find minimal feature changes that reduce
    predicted attrition risk below a target threshold.
    """
    
    # Features that should NEVER be changed (protected or immutable attributes)
    PROTECTED_FEATURES = {
        'Age', 'Gender', 'MaritalStatus', 'Over18', 
        'EmployeeNumber', 'EmployeeCount', 'StandardHours',
        'Gender_Male', 'Gender_Female',
        'MaritalStatus_Single', 'MaritalStatus_Married', 'MaritalStatus_Divorced'
    }
    
    def __init__(self, feature_bounds: Optional[Dict[str, tuple]] = None):
        """
        Initialize the counterfactual generator.
        
        Args:
            feature_bounds: Optional dict mapping feature names to (min, max) tuples
                           for realistic value constraints.
                           Example: {"MonthlyIncome": (1000, 20000)}
        """
        self.feature_bounds = feature_bounds or {}
    
    def generate(
        self,
        predict_proba_fn: Callable[[Dict[str, Union[float, int]]], float],
        x: Dict[str, Union[float, int]],
        candidate_features: List[str],
        target: float = 0.40,
        max_changes: int = 3,
        max_trials: int = 200
    ) -> CounterfactualResult:
        """
        Generate counterfactual explanation.
        
        Args:
            predict_proba_fn: Function that takes a feature dict and returns attrition probability (float)
            x: Current feature values (numeric, model-ready)
            candidate_features: List of feature names allowed to change
            target: Target attrition probability threshold
            max_changes: Maximum number of features to change
            max_trials: Maximum number of model evaluations
            
        Returns:
            CounterfactualResult with proposed changes
        """
        # Filter out protected features
        safe_candidates = [
            f for f in candidate_features 
            if f not in self.PROTECTED_FEATURES and f in x
        ]
        
        if not safe_candidates:
            # Try to compute original score even with no candidates
            try:
                original_score = predict_proba_fn(x)
                tried = 1
                success = original_score <= target
                new_score = original_score
            except Exception:
                original_score = float('nan')
                new_score = float('nan')
                tried = 0
                success = False
            
            return CounterfactualResult(
                original_score=original_score,
                target_score=target,
                new_score=new_score,
                changes=[],
                success=success,
                tried=tried
            )
        
        # Evaluate original
        original_score = predict_proba_fn(x)
        tried = 1
        
        # If already below target, return success
        if original_score <= target:
            return CounterfactualResult(
                original_score=original_score,
                target_score=target,
                new_score=original_score,
                changes=[],
                success=True,
                tried=tried
            )
        
        # Initialize working copy and change history
        current_x = copy.deepcopy(x)
        current_score = original_score
        changes_made = []
        
        # Greedy search loop
        for change_iteration in range(max_changes):
            if current_score <= target:
                break
            
            if tried >= max_trials:
                break
            
            best_feature = None
            best_new_value = None
            best_score = current_score
            best_change_type = None
            
            # Try each candidate feature
            for feature in safe_candidates:
                # Skip if already changed (optional: could allow re-changing)
                if any(c.feature == feature for c in changes_made):
                    continue
                
                current_value = current_x.get(feature)
                if current_value is None:
                    continue
                
                # Generate proposals for this feature
                proposals = self._proposals_for_feature(feature, current_value)
                
                # Evaluate each proposal
                for new_value, change_type in proposals:
                    if tried >= max_trials:
                        break
                    
                    # Create candidate counterfactual
                    candidate_x = self._apply_change(current_x, feature, new_value)
                    
                    # Evaluate
                    try:
                        candidate_score = predict_proba_fn(candidate_x)
                        tried += 1
                    except Exception:
                        # Skip if prediction fails
                        continue
                    
                    # Keep if better
                    if candidate_score < best_score:
                        best_score = candidate_score
                        best_feature = feature
                        best_new_value = new_value
                        best_change_type = change_type
                    
                    # Early exit if target reached
                    if candidate_score <= target:
                        break
                
                if best_score <= target:
                    break
            
            # If no improvement found, stop
            if best_feature is None or best_score >= current_score:
                break
            
            # Apply best change
            old_value = current_x[best_feature]
            current_x = self._apply_change(current_x, best_feature, best_new_value)
            current_score = best_score
            
            # Record change
            change = CounterfactualChange(
                feature=best_feature,
                old_value=old_value,
                new_value=best_new_value,
                change_type=best_change_type,
                note=self._generate_change_note(best_feature, old_value, best_new_value, best_change_type)
            )
            changes_made.append(change)
        
        # Return result
        success = current_score <= target
        
        return CounterfactualResult(
            original_score=original_score,
            target_score=target,
            new_score=current_score,
            changes=changes_made,
            success=success,
            tried=tried
        )
    
    def _is_binary(self, value: Union[float, int]) -> bool:
        """Check if a value appears to be binary (0 or 1)."""
        try:
            return float(value) in [0.0, 1.0]
        except (ValueError, TypeError):
            return False
    
    def _clamp(self, feature: str, value: Union[float, int]) -> Union[float, int]:
        """Clamp value within feature bounds if defined."""
        if feature not in self.feature_bounds:
            return value
        
        min_val, max_val = self.feature_bounds[feature]
        
        # Handle integer bounds
        if isinstance(min_val, int) and isinstance(max_val, int):
            return max(min_val, min(max_val, int(round(value))))
        
        return max(min_val, min(max_val, float(value)))
    
    def _is_small_range_ordinal(self, feature: str) -> bool:
        """
        Check if feature has small bounded range (likely ordinal like 1-4 satisfaction scales).
        """
        if feature not in self.feature_bounds:
            return False
        
        min_val, max_val = self.feature_bounds[feature]
        try:
            range_size = max_val - min_val
            return range_size <= 5
        except (TypeError, ValueError):
            return False
    
    def _proposals_for_feature(
        self, 
        feature: str, 
        value: Union[float, int]
    ) -> List[tuple]:
        """
        Generate candidate new values for a feature.
        
        Returns:
            List of unique (new_value, change_type) tuples
        """
        proposals = []
        seen_values = set()
        
        # Binary feature (0/1)
        if self._is_binary(value):
            # Try flipping
            new_val = 1 - int(value)
            change_type = "set"
            if new_val not in seen_values:
                proposals.append((new_val, change_type))
                seen_values.add(new_val)
        
        # Continuous or integer feature
        else:
            try:
                numeric_val = float(value)
                
                # Determine if integer-valued
                is_integer = isinstance(value, int) or float(value).is_integer()
                
                # Special handling for small-range ordinal features (e.g., 1-4 satisfaction scales)
                if self._is_small_range_ordinal(feature):
                    # Use integer steps instead of percentages
                    for delta in [1, 2]:
                        # Increase
                        inc_val = self._clamp(feature, int(numeric_val) + delta)
                        if inc_val != value and inc_val not in seen_values:
                            proposals.append((inc_val, "increase"))
                            seen_values.add(inc_val)
                        
                        # Decrease
                        dec_val = self._clamp(feature, int(numeric_val) - delta)
                        if dec_val != value and dec_val not in seen_values:
                            proposals.append((dec_val, "decrease"))
                            seen_values.add(dec_val)
                
                else:
                    # Standard percentage-based perturbations for large-range features
                    percentages = [0.05, 0.10, 0.20]
                    
                    for pct in percentages:
                        # Increase
                        increase_val = numeric_val * (1 + pct)
                        if is_integer:
                            increase_val = int(round(increase_val))
                        increase_val = self._clamp(feature, increase_val)
                        
                        if increase_val != value and increase_val not in seen_values:
                            proposals.append((increase_val, "increase"))
                            seen_values.add(increase_val)
                        
                        # Decrease
                        decrease_val = numeric_val * (1 - pct)
                        if is_integer:
                            decrease_val = int(round(decrease_val))
                        decrease_val = self._clamp(feature, decrease_val)
                        
                        if decrease_val != value and decrease_val not in seen_values:
                            proposals.append((decrease_val, "decrease"))
                            seen_values.add(decrease_val)
                    
                    # For integers, also try ±1, ±2
                    if is_integer:
                        for delta in [1, 2]:
                            inc_val = self._clamp(feature, int(numeric_val) + delta)
                            dec_val = self._clamp(feature, int(numeric_val) - delta)
                            
                            if inc_val != value and inc_val not in seen_values:
                                proposals.append((inc_val, "increase"))
                                seen_values.add(inc_val)
                            if dec_val != value and dec_val not in seen_values:
                                proposals.append((dec_val, "decrease"))
                                seen_values.add(dec_val)
            
            except (ValueError, TypeError):
                # Can't generate numeric proposals
                pass
        
        return proposals
    
    def _apply_change(
        self, 
        x: Dict[str, Union[float, int]], 
        feature: str, 
        new_value: Union[float, int]
    ) -> Dict[str, Union[float, int]]:
        """
        Create a copy of x with the feature changed.
        
        Args:
            x: Original feature dict
            feature: Feature name to change
            new_value: New value
            
        Returns:
            New feature dict with change applied
        """
        new_x = copy.deepcopy(x)
        new_x[feature] = new_value
        return new_x
    
    def _generate_change_note(
        self, 
        feature: str, 
        old_value: Union[float, int], 
        new_value: Union[float, int],
        change_type: str
    ) -> str:
        """Generate a human-readable note describing the change."""
        
        # Format values nicely
        if isinstance(old_value, float):
            old_str = f"{old_value:.2f}"
        else:
            old_str = str(old_value)
        
        if isinstance(new_value, float):
            new_str = f"{new_value:.2f}"
        else:
            new_str = str(new_value)
        
        # Binary features
        if self._is_binary(old_value):
            if feature.endswith('_Yes') or feature.endswith('_No'):
                base = feature.rsplit('_', 1)[0]
                if new_value == 1:
                    return f"Set {base} to Yes"
                else:
                    return f"Set {base} to No"
            else:
                return f"Change {feature} from {old_str} to {new_str}"
        
        # Numeric features
        if change_type == "increase":
            delta = new_value - old_value
            if isinstance(delta, float):
                return f"Increase {feature} by {delta:.2f} (from {old_str} to {new_str})"
            else:
                return f"Increase {feature} by {delta} (from {old_str} to {new_str})"
        elif change_type == "decrease":
            delta = old_value - new_value
            if isinstance(delta, float):
                return f"Decrease {feature} by {delta:.2f} (from {old_str} to {new_str})"
            else:
                return f"Decrease {feature} by {delta} (from {old_str} to {new_str})"
        else:
            return f"Change {feature} from {old_str} to {new_str}"


# Demo usage
if __name__ == "__main__":
    
    # Define a simple fake prediction function (linear scoring)
    # High risk factors: OverTime_Yes, low MonthlyIncome, high YearsSinceLastPromotion, 
    # high DistanceFromHome, low WorkLifeBalance
    def fake_predict_proba(x: Dict[str, float]) -> float:
        """
        Fake attrition prediction function for demonstration.
        Returns a probability between 0 and 1.
        """
        score = 0.3  # baseline
        
        # OverTime increases risk
        score += x.get('OverTime_Yes', 0) * 0.25
        
        # Low income increases risk
        income = x.get('MonthlyIncome', 5000)
        if income < 5000:
            score += 0.15
        
        # Years since promotion increases risk
        years_promo = x.get('YearsSinceLastPromotion', 0)
        score += min(years_promo * 0.05, 0.20)
        
        # Distance from home increases risk
        distance = x.get('DistanceFromHome', 0)
        score += min(distance * 0.005, 0.15)
        
        # Low work-life balance increases risk
        wlb = x.get('WorkLifeBalance', 3)
        if wlb <= 2:
            score += 0.15
        
        # Low job satisfaction increases risk
        job_sat = x.get('JobSatisfaction', 3)
        if job_sat <= 2:
            score += 0.10
        
        # Clamp to [0, 1]
        return max(0.0, min(1.0, score))
    
    # Example employee with high attrition risk
    sample_employee = {
        'Age': 35,
        'MonthlyIncome': 3500,
        'YearsAtCompany': 5,
        'YearsSinceLastPromotion': 4,
        'YearsInCurrentRole': 3,
        'DistanceFromHome': 25,
        'OverTime_Yes': 1,
        'OverTime_No': 0,
        'WorkLifeBalance': 2,
        'JobSatisfaction': 2,
        'EnvironmentSatisfaction': 3,
        'JobInvolvement': 3,
        'PerformanceRating': 3
    }
    
    # Define feature bounds for realism
    bounds = {
        'MonthlyIncome': (1000, 20000),
        'DistanceFromHome': (1, 30),
        'YearsSinceLastPromotion': (0, 15),
        'WorkLifeBalance': (1, 4),
        'JobSatisfaction': (1, 4),
        'EnvironmentSatisfaction': (1, 4),
        'JobInvolvement': (1, 4)
    }
    
    # Define candidate features (exclude protected attributes)
    candidates = [
        'MonthlyIncome',
        'YearsSinceLastPromotion',
        'DistanceFromHome',
        'OverTime_Yes',
        'WorkLifeBalance',
        'JobSatisfaction',
        'EnvironmentSatisfaction',
        'JobInvolvement'
    ]
    
    # Generate counterfactual
    generator = CounterfactualGenerator(feature_bounds=bounds)
    
    result = generator.generate(
        predict_proba_fn=fake_predict_proba,
        x=sample_employee,
        candidate_features=candidates,
        target=0.40,
        max_changes=3,
        max_trials=200
    )
    
    # Print results
    print("=" * 80)
    print("COUNTERFACTUAL ANALYSIS REPORT")
    print("=" * 80)
    print(json.dumps(asdict(result), indent=2))
    print("=" * 80)
    
    # Additional interpretation
    print("\nINTERPRETATION:")
    print(f"Original attrition risk: {result.original_score:.2%}")
    print(f"Target threshold: {result.target_score:.2%}")
    print(f"New predicted risk: {result.new_score:.2%}")
    print(f"Success: {result.success}")
    print(f"Model evaluations: {result.tried}")
    
    if result.changes:
        print("\nRECOMMENDED CHANGES:")
        for i, change in enumerate(result.changes, 1):
            print(f"{i}. {change.note}")
    else:
        print("\nNo changes needed - already below target threshold.")
    
    print("=" * 80)