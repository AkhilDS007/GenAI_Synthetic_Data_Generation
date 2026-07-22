import os
import pandas as pd
import numpy as np

np.random.seed(42)

os.makedirs("data", exist_ok=True)

# Generate 5,000 rows
n_rows = 5000

# 1. Generate Identifiers
encounter_ids = [f"ENC-{i:06d}" for i in range(1, n_rows + 1)]
patient_ids = [f"PAT-{np.random.randint(1, 3001):05d}" for _ in range(n_rows)]

# 2. Generate Categorical & Numeric Data
diagnosis_codes = np.random.choice(
    ['J45' , 'E11', 'I10', 'N18', 'Rare_Z99'], 
    n_rows, 
    p=[0.25, 0.30, 0.35, 0.09, 0.01]
)
payer_types = np.random.choice(
    ['Medicare', 'Medicaid', 'Private', 'Uninsured'], 
    n_rows, 
    p=[0.4, 0.2, 0.35, 0.05]
)
encounter_statuses = np.random.choice(
    ['Discharged', 'Transferred', 'Left_AMA'], 
    n_rows, 
    p=[0.85, 0.10, 0.05]
)

# Numeric: Length of stay (slightly correlated with diagnosis for realism)
base_los = np.random.exponential(scale=3, size=n_rows)
los_multiplier = np.where(diagnosis_codes == 'I10', 1.5, 1.0)
length_of_stay = np.ceil(base_los * los_multiplier).clip(1, 45).astype(int)

# 3. Generate Temporal Data (Enforcing the Business Rule)
# Create random admission dates throughout the year 2025
random_minute_offsets = pd.to_timedelta(np.random.randint(0, 365*24*60, n_rows), unit='m')
admission_dates = pd.to_datetime('2025-01-01') + random_minute_offsets

# Discharge date is strictly Admission + Length of Stay
discharge_dates = admission_dates + pd.to_timedelta(length_of_stay, unit='D')

data = pd.DataFrame({
    "encounter_id": encounter_ids,
    "patient_id": patient_ids,
    "diagnosis_code": diagnosis_codes,
    "payer_type": payer_types,
    "encounter_status": encounter_statuses,
    "length_of_stay": length_of_stay,
    "admission_date": admission_dates,
    "discharge_date": discharge_dates
})

data.to_csv("data/clinical_encounters.csv", index=False)

print(f"Created data/clinical_encounters.csv with {len(data)} rows")