"""
llm_reporter.py

Generates human-readable retention reports using Google Gemini API.
Falls back to rule-based template if API is unavailable or fails.
"""

import os
import json
import time
from typing import Dict, List, Any


class GeminiRetentionReporter:
    """
    Generates professional retention reports using Gemini LLM.
    
    Provides deterministic fallback if API is unavailable.
    """
    
    # Features that must be excluded (identifiers and protected attributes)
    DENYLIST_FEATURES = {
        'EmployeeNumber', 'EmployeeCount', 'StandardHours', 
        'Over18', 'Attrition', 'Gender', 'Age', 'MaritalStatus',
        'Gender_Male', 'Gender_Female',
        'MaritalStatus_Single', 'MaritalStatus_Married', 'MaritalStatus_Divorced'
    }
    
    def __init__(self, model: str = "gemini-flash-latest", temperature: float = 0.2, debug: bool = False):
        """
        Initialize the Gemini reporter.
        
        Args:
            model: Gemini model name
            temperature: Generation temperature (lower = more deterministic)
            debug: Enable debug logging
        """
        self.model = model
        self.temperature = temperature
        self.debug = debug
        self.api_key = os.environ.get('GEMINI_API_KEY', '')
    
    def generate_markdown(
        self,
        employee_ref: str,
        risk_score: float,
        risk_level: str,
        top_drivers: List[Dict[str, Any]],
        actions: List[Dict[str, Any]],
        counterfactual: Dict[str, Any],
        safe_features: Dict[str, Any]
    ) -> str:
        """
        Generate a professional retention report in Markdown.
        
        Args:
            employee_ref: Non-identifying reference (e.g., "Employee A", "ID-XXX")
            risk_score: Attrition probability (0.0 to 1.0)
            risk_level: "LOW", "MEDIUM", or "HIGH"
            top_drivers: List of feature importance dicts
            actions: List of retention action dicts
            counterfactual: Counterfactual analysis result dict
            safe_features: Employee features (sanitized, no PII)
            
        Returns:
            Markdown-formatted report string
        """
        sanitized_features = self._sanitize_features(safe_features)
        sorted_actions = sorted(actions, key=lambda x: x.get('priority', 999))
        
        # Try Gemini API if key exists
        if self.api_key:
            try:
                prompt = self._build_prompt(
                    employee_ref=employee_ref,
                    risk_score=risk_score,
                    risk_level=risk_level,
                    top_drivers=top_drivers,
                    actions=sorted_actions,
                    counterfactual=counterfactual,
                    features=sanitized_features
                )
                
                markdown = self._call_gemini(prompt)
                
                if markdown and markdown.strip():
                    return markdown
            
            except Exception:
                pass  # Silently fall back
        
        # Fallback to rule-based template
        return self._fallback_markdown(
            employee_ref=employee_ref,
            risk_score=risk_score,
            risk_level=risk_level,
            top_drivers=top_drivers,
            actions=sorted_actions,
            counterfactual=counterfactual,
            features=sanitized_features
        )
    
    def _sanitize_features(self, raw: Dict[str, Any]) -> Dict[str, Any]:
        """
        Remove protected and identifying features using denylist approach.
        Allows all features EXCEPT those in DENYLIST_FEATURES.
        
        Args:
            raw: Raw feature dictionary
            
        Returns:
            Sanitized feature dictionary
        """
        sanitized = {}
        
        for key, value in raw.items():
            if key in self.DENYLIST_FEATURES:
                continue
            
            if isinstance(value, str) and len(value) > 200:
                sanitized[key] = value[:200] + "..."
            else:
                sanitized[key] = value
        
        return sanitized
    
    def _build_prompt(
        self,
        employee_ref: str,
        risk_score: float,
        risk_level: str,
        top_drivers: List[Dict[str, Any]],
        actions: List[Dict[str, Any]],
        counterfactual: Dict[str, Any],
        features: Dict[str, Any]
    ) -> str:
        """
        Build a polished, HR-friendly retention report prompt.
        
        Returns:
            Formatted prompt string
        """
        # Format top drivers
        drivers_text = ""
        if top_drivers:
            for i, driver in enumerate(top_drivers[:5], 1):
                feature = driver.get("feature", "Unknown")
                impact = driver.get("impact", 0)
                direction = driver.get("direction", "affects")
                
                driver_line = f"{i}. {feature} (Impact: {impact:.1%}, Direction: {direction}"
                if "contribution" in driver:
                    driver_line += f", Contribution: {driver['contribution']:.3f}"
                driver_line += ")\n"
                
                drivers_text += driver_line
        else:
            drivers_text = "No driver data available.\n"
        
        # Format actions
        actions_text = ""
        if actions:
            for i, action in enumerate(actions, 1):
                title = action.get("title", "Action")
                desc = action.get("description", "No description")
                actions_text += f"{i}. {title}: {desc}\n"
        else:
            actions_text = "None provided by system.\n"
        
        # Format counterfactual
        cf_success = counterfactual.get("success", False)
        cf_changes = counterfactual.get("changes", {})
        new_score = counterfactual.get("new_score")
        
        cf_text = ""
        if cf_success and cf_changes:
            cf_text = f"Success: Yes\nPredicted Score if changes applied: {new_score}\nSuggested Changes:\n"
            for change in cf_changes:
                note = change.get("note", "")
                if note:
                    cf_text += f"  - {note}\n"
        else:
            cf_text = "Success: No\nThe ML algorithm did not find changes that would reduce risk below target threshold.\n"
        
        prompt = f"""You are an expert HR retention analyst. Write a professional, actionable employee retention report in Markdown format.

EMPLOYEE DATA:
- Reference: {employee_ref}
- Attrition Risk: {risk_score:.1%} ({risk_level})
- Employee Details: {json.dumps(features, indent=2)}

TOP RETENTION DRIVERS (from ML analysis):
{drivers_text}

AVAILABLE RETENTION ACTIONS (from ML system):
{actions_text}

COUNTERFACTUAL ANALYSIS (from ML system):
{cf_text}

CRITICAL INSTRUCTIONS:
1. Output ONLY valid Markdown - no preamble, no meta-commentary.
2. Be specific and actionable. Reference actual driver names and numeric values from the data above.
3. Focus on HR best practices and realistic, feasible interventions.

HANDLING MISSING DATA:
- If NO ACTIONS were provided by the ML system, you MUST invent 3-5 realistic, specific retention actions based on the top drivers and employee data. Make them concrete and prioritized.
- If COUNTERFACTUAL ANALYSIS shows no success or no changes, you MUST propose 2-3 "Suggested What-If Scenarios" (clearly labeled as your suggestions, not ML-derived). Base them on the top drivers.
- You may propose reasonable interventions even if the ML system didn't output them.
- DO NOT add any personal identifiable information or protected attributes.

REQUIRED REPORT STRUCTURE (use exactly these section headers):

# Employee Retention Report: {employee_ref}

## Executive Summary
(2-3 sentences: state the risk level, urgency, and primary concern based on the data)

## Key Attrition Drivers
(List the top drivers with brief explanation of why each matters for this employee. Use the actual driver names and impacts from the data.)

## Recommended Retention Actions
(Present 3-5 actions as a prioritized table or numbered list. Include: Priority, Action Title, Description, Expected Outcome, Cost/Effort tier.
If no actions were provided, CREATE realistic actions based on the drivers.)

## What-If Scenarios / Counterfactual Analysis
(If counterfactual succeeded: show the specific changes and expected outcome.
If counterfactual failed or was empty: CREATE 2-3 suggested scenarios like "If we reduced overtime..." or "If we increased salary by X%..." with estimated impact. Label them clearly as "Suggested scenarios".)

## Next 7 Days Action Checklist
(Provide exactly 5 specific, immediate action items for HR/manager to execute in the next week. Make them concrete and actionable.)

---

Generate the complete report now in Markdown format:
"""
        return prompt
    
    def _call_gemini(self, prompt: str) -> str:
        """
        Call Gemini API to generate text.
        
        Args:
            prompt: Input prompt
            
        Returns:
            Generated text
        """
        try:
            from google import genai
            
            client = genai.Client(api_key=self.api_key)
            
            response = client.models.generate_content(
                model=self.model,
                contents=prompt,
                config={
                    'temperature': self.temperature,
                    'max_output_tokens': 2048,
                }
            )
            
            if hasattr(response, 'text'):
                return response.text
            elif hasattr(response, 'candidates') and response.candidates:
                if hasattr(response.candidates[0], 'content'):
                    content = response.candidates[0].content
                    if hasattr(content, 'parts') and content.parts:
                        return content.parts[0].text
            
            return ""
        
        except ImportError:
            return self._call_gemini_http(prompt)
    
    def _call_gemini_http(self, prompt: str) -> str:
        """
        Call Gemini API using urllib (no external dependencies).
        
        Args:
            prompt: Input prompt
            
        Returns:
            Generated text (empty string on failure)
        """
        import urllib.request
        import urllib.error
        
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.api_key}"
        
        request_body = {
            "contents": [{
                "parts": [{
                    "text": prompt
                }]
            }],
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": 2048,
            },
            "safetySettings": [
                {
                    "category": "HARM_CATEGORY_HARASSMENT",
                    "threshold": "BLOCK_MEDIUM_AND_ABOVE"
                },
                {
                    "category": "HARM_CATEGORY_HATE_SPEECH",
                    "threshold": "BLOCK_MEDIUM_AND_ABOVE"
                },
                {
                    "category": "HARM_CATEGORY_SEXUALLY_EXPLICIT",
                    "threshold": "BLOCK_MEDIUM_AND_ABOVE"
                },
                {
                    "category": "HARM_CATEGORY_DANGEROUS_CONTENT",
                    "threshold": "BLOCK_MEDIUM_AND_ABOVE"
                }
            ]
        }
        
        headers = {'Content-Type': 'application/json'}
        data = json.dumps(request_body).encode('utf-8')
        
        time.sleep(0.5)  # Rate limit protection
        
        req = urllib.request.Request(url, data=data, headers=headers)
        
        # Retry logic for rate limiting
        max_retries = 3
        retry_delays = [2, 4, 8]
        
        for attempt in range(max_retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=30) as response:
                    response_data = response.read().decode('utf-8')
                    response_json = json.loads(response_data)
                    
                    if 'candidates' in response_json and response_json['candidates']:
                        candidate = response_json['candidates'][0]
                        if 'content' in candidate:
                            content = candidate['content']
                            if 'parts' in content and content['parts']:
                                return content['parts'][0].get('text', '')
                    
                    return ""
            
            except urllib.error.HTTPError as e:
                if e.code == 429 and attempt < max_retries:
                    time.sleep(retry_delays[attempt])
                    req = urllib.request.Request(url, data=data, headers=headers)
                    continue
                return ""
            except Exception:
                return ""
    
    def _fallback_markdown(
        self,
        employee_ref: str,
        risk_score: float,
        risk_level: str,
        top_drivers: List[Dict[str, Any]],
        actions: List[Dict[str, Any]],
        counterfactual: Dict[str, Any],
        features: Dict[str, Any]
    ) -> str:
        """
        Generate a rule-based Markdown report (fallback).
        
        Returns:
            Markdown-formatted report
        """
        lines = []
        
        # Header
        lines.append(f"# Employee Retention Report: {employee_ref}")
        lines.append("")
        lines.append(f"**Generated:** Fallback Template")
        lines.append(f"**Risk Level:** {risk_level} ({risk_score:.1%})")
        lines.append("")
        
        # Executive Summary
        lines.append("## Executive Summary")
        lines.append("")
        
        urgency = "immediate" if risk_level == "HIGH" else "prompt" if risk_level == "MEDIUM" else "proactive"
        
        lines.append(f"This employee has a **{risk_level}** attrition risk with a predicted probability of {risk_score:.1%}. "
                    f"{urgency.capitalize()} action is recommended. ")
        
        if top_drivers:
            top_feature = top_drivers[0].get('feature', 'unknown')
            lines.append(f"The primary driver is {top_feature}. ")
        
        lines.append(f"{len(actions)} retention strategies have been identified based on evidence-based interventions.")
        lines.append("")
        
        # Key Drivers
        lines.append("## Key Attrition Drivers")
        lines.append("")
        
        if top_drivers:
            for i, driver in enumerate(top_drivers[:5], 1):
                feature = driver.get('feature', 'Unknown')
                impact = driver.get('impact', 0.0)
                direction = driver.get('direction', 'affects')
                lines.append(f"{i}. **{feature}** (Impact: {impact:.1%}) - {direction} attrition risk")
        else:
            lines.append("Not available.")
        
        lines.append("")
        
        # Recommended Actions
        lines.append("## Recommended Retention Actions")
        lines.append("")
        
        if actions:
            for i, action in enumerate(actions, 1):
                title = action.get('title', 'Untitled Action')
                description = action.get('description', '')
                cost_tier = action.get('cost_tier', 'MEDIUM')
                expected_effect = action.get('expected_effect', '')
                rationale = action.get('rationale', '')
                
                lines.append(f"### {i}. {title}")
                lines.append("")
                lines.append(f"**Cost:** {cost_tier}")
                lines.append("")
                lines.append(f"{description}")
                lines.append("")
                if expected_effect:
                    lines.append(f"**Expected Effect:** {expected_effect}")
                    lines.append("")
                if rationale:
                    lines.append(f"**Rationale:** {rationale}")
                    lines.append("")
        else:
            lines.append("No specific actions identified.")
            lines.append("")
        
        # Counterfactual Analysis
        lines.append("## Counterfactual Analysis: What Would Reduce Risk?")
        lines.append("")
        
        cf_success = counterfactual.get('success', False)
        cf_changes = counterfactual.get('changes', [])
        cf_new_score = counterfactual.get('new_score', risk_score)
        cf_target = counterfactual.get('target_score', 0.40)
        
        if cf_success and cf_changes:
            lines.append(f"Modeling suggests that the following {len(cf_changes)} change(s) would reduce attrition risk "
                        f"from {risk_score:.1%} to {cf_new_score:.1%} (below the {cf_target:.1%} threshold):")
            lines.append("")
            
            for change in cf_changes:
                note = change.get('note', '')
                if note:
                    lines.append(f"- {note}")
        else:
            lines.append("Counterfactual analysis did not identify changes that would reduce risk below target threshold.")
        
        lines.append("")
        
        # Next 7 Days Checklist
        lines.append("## Next 7 Days Action Checklist")
        lines.append("")
        
        checklist = []
        
        if actions and len(actions) > 0:
            top_action = actions[0]
            checklist.append(f"Schedule meeting to discuss: {top_action.get('title', 'retention strategy')}")
        else:
            checklist.append("Schedule retention discussion with employee and manager")
        
        if any('compensation' in a.get('title', '').lower() for a in actions):
            checklist.append("Conduct market salary benchmarking analysis")
        
        if any('career' in a.get('title', '').lower() or 'promotion' in a.get('title', '').lower() for a in actions):
            checklist.append("Draft career development plan with clear promotion timeline")
        
        if any('overtime' in a.get('title', '').lower() or 'workload' in a.get('title', '').lower() for a in actions):
            checklist.append("Review current workload and redistribute if necessary")
        
        checklist.append("Document all discussions and commitments made")
        
        # Pad to 5 items
        while len(checklist) < 5:
            if len(checklist) == 1:
                checklist.append("Review employee's recent performance and contributions")
            elif len(checklist) == 2:
                checklist.append("Identify any immediate workplace concerns or blockers")
            elif len(checklist) == 3:
                checklist.append("Engage with employee's manager for additional context")
            else:
                checklist.append("Set follow-up meeting for 30 days to track progress")
        
        for item in checklist[:5]:
            lines.append(f"- [ ] {item}")
        
        lines.append("")
        
        # Footer
        lines.append("---")
        lines.append("")
        lines.append("*This report was generated using automated analysis. All recommendations should be "
                    "reviewed by HR professionals before implementation.*")
        
        return "\n".join(lines)