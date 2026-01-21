# Employee Retention Report: Employee-478

## Executive Summary

Employee-478 presents an extremely high attrition risk of 97.3%, demanding immediate and critical intervention. The primary drivers of this risk are an unsustainable workload, characterized by frequent business travel and mandatory overtime, coupled with severe dissatisfaction in the work environment (Environment Satisfaction score of 1). The employee, currently in a high-pressure, entry-level Sales Representative role (Job Level 1), is highly susceptible to burnout and external offers.

## Key Attrition Drivers

The following factors, identified by the predictive model, are the most significant contributors to the high attrition risk for Employee-478:

| Driver | Impact | Employee Data | Explanation |
| :--- | :--- | :--- | :--- |
| **OverTime_Yes** | 24.5% | Yes | This is the single largest risk factor, indicating excessive and likely mandatory working hours, leading directly to burnout and poor Work-Life Balance (score 3). |
| **BusinessTravel_Travel_Frequently** | 21.1% | Frequent | High travel demands significantly erode personal time and contribute heavily to the overall workload burden, compounding the negative effect of overtime. |
| **JobRole_Sales Representative** | 12.6% | Sales Representative (Level 1) | This role, especially at Job Level 1 with a low Monthly Income ($2,174), suggests high pressure and low perceived value, increasing market mobility. |
| **EnvironmentSatisfaction** | 9.9% | Score 1 (Lowest) | The employee is profoundly dissatisfied with their physical and/or psychological work environment, which is a critical indicator of imminent departure. |
| **Age** | 9.7% | N/A (Likely young) | While age data is suppressed, the model flags this as a driver. Given 3 Total Working Years and Job Level 1, the employee is likely young and highly mobile if core needs are unmet. |

## Recommended Retention Actions

Since the ML system provided no specific actions, the following interventions are prioritized based on addressing the top drivers (OverTime, Travel, and Environment Satisfaction 1).

| Priority | Action Title | Description | Expected Outcome | Cost/Effort Tier |
| :--- | :--- | :--- | :--- | :--- |
| **1 (Critical)** | **Immediate Overtime/Travel Audit** | Mandate a 30-day reduction plan to eliminate non-essential overtime and reduce travel frequency by at least 25%. Reallocate tasks or provide temporary support. | Immediate reduction in the top two attrition drivers (24.5% and 21.1% impact). | Medium Effort / Low Cost |
| **2 (Critical)** | **Address Environment Dissatisfaction** | Conduct a confidential, immediate "Stay Interview" focused specifically on the reasons for the Environment Satisfaction score of 1. Intervene immediately (e.g., change workspace, address team conflict, provide necessary resources). | Improve Environment Satisfaction score (9.9% driver) and demonstrate organizational care. | Low Effort / Low Cost |
| **3 (High)** | **Accelerated Career Path Review** | Initiate a formal discussion regarding promotion from Job Level 1 to Job Level 2 within the next 6 months. Tie performance metrics to this advancement and provide a clear path for increased compensation. | Mitigate the Job Role risk (12.6% driver) and address low income ($2,174), improving long-term commitment. | Medium Effort / Medium Cost |
| **4 (Medium)** | **Workload Rebalancing & Training** | Enroll the employee in time management or stress reduction training, specifically tailored for high-travel roles. Ensure the manager is trained on recognizing and preventing burnout. | Provide coping mechanisms and structural support to manage necessary workload components. | Low Effort / Low Cost |

## What-If Scenarios / Counterfactual Analysis

The ML algorithm reported failure, indicating that no simple change reduced the risk below the target threshold. This confirms the severity and multi-faceted nature of the risk. We propose the following suggested scenarios to estimate potential impact:

| Suggested What-If Scenario | Change Applied | Estimated Impact on Risk | Rationale |
| :--- | :--- | :--- | :--- |
| **Scenario 1: Eliminate Overtime** | Change `OverTime` from "Yes" to "No". | Significant Reduction (