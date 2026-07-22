import os
import pandas as pd
from sdv.metadata import SingleTableMetadata
from sdv.evaluation.single_table import evaluate_quality, run_diagnostic
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder

os.makedirs("output", exist_ok=True)

real_data = pd.read_csv("data/clinical_encounters.csv")
synthetic_data = pd.read_csv("output/synthetic_encounters.csv")

# 2. Build Metadata (matching our training setup)
metadata = SingleTableMetadata()
metadata.detect_from_dataframe(data=real_data)
metadata.update_column(column_name="encounter_id", sdtype="id")
metadata.update_column(column_name="patient_id", sdtype="id")

# 3. SDV Statistical Similarity
print("Running diagnostic and quality evaluation...")
diagnostic = run_diagnostic(real_data, synthetic_data, metadata)
quality_report = evaluate_quality(real_data, synthetic_data, metadata)

overall_score = quality_report.get_score()
column_shapes = quality_report.get_details(property_name="Column Shapes")
column_pair_trends = quality_report.get_details(property_name="Column Pair Trends")

# 4. Machine Learning Utility Test
print("Running ML Utility validation...")
# Task: Predict 'encounter_status' based on 'diagnosis_code', 'payer_type', and 'length_of_stay'
features = ["diagnosis_code", "payer_type", "length_of_stay"]
target = "encounter_status"

# We encode categorical text into numbers so scikit-learn can read them
combined = pd.concat([real_data, synthetic_data])
le_diag = LabelEncoder().fit(combined["diagnosis_code"])
le_payer = LabelEncoder().fit(combined["payer_type"])
le_status = LabelEncoder().fit(combined["encounter_status"])

def prep_ml_data(df):
    df_ml = df[features + [target]].copy()
    df_ml["diagnosis_code"] = le_diag.transform(df_ml["diagnosis_code"])
    df_ml["payer_type"] = le_payer.transform(df_ml["payer_type"])
    df_ml["encounter_status"] = le_status.transform(df_ml["encounter_status"])
    return df_ml.drop(columns=[target]), df_ml[target]

X_real, y_real = prep_ml_data(real_data)
X_synth, y_synth = prep_ml_data(synthetic_data)

X_train_real, X_test_real, y_train_real, y_test_real = train_test_split(
    X_real, y_real, test_size=0.2, random_state=42
)
# Train on Real Data
model_real = RandomForestClassifier(random_state=42)                    
model_real.fit(X_train_real, y_train_real)
real_accuracy = accuracy_score(y_test_real, model_real.predict(X_test_real))

# Train on Synthetic Data
model_synth = RandomForestClassifier(random_state=42)
model_synth.fit(X_synth, y_synth)
synth_accuracy = accuracy_score(y_test_real, model_synth.predict(X_test_real))

# 5. Generate and Save the QA Report
with open("output/quality_report.txt", "w") as f:
    f.write("=== PHASE 4: STATISTICAL SIMILARITY & ML UTILITY REPORT ===\n\n")
    f.write(f"Overall Quality Score: {overall_score:.4f}\n\n")
    
    f.write("--- 1. Univariate Distribution (Column Shapes) ---\n")
    f.write("Measures how closely the distribution of each individual column matches the real data.\n")
    f.write(column_shapes.to_string())
    
    f.write("\n\n--- 2. Association & Correlation (Column Pair Trends) ---\n")
    f.write("Measures if relationships between columns (e.g., diagnosis and length of stay) are preserved.\n")
    f.write(column_pair_trends.to_string())
    
    f.write("\n\n--- 3. Machine Learning Utility Test ---\n")
    f.write("Task: Predict 'encounter_status' using diagnosis, payer, and length of stay.\n")
    f.write(f"Model trained on REAL data accuracy:      {real_accuracy:.4f}\n")
    f.write(f"Model trained on SYNTHETIC data accuracy: {synth_accuracy:.4f}\n")
    f.write(f"Utility Gap (Real - Synthetic accuracy):  {abs(real_accuracy - synth_accuracy):.4f}\n")

print(f"Overall Quality Score: {overall_score:.4f}")
print(f"Real Model Accuracy: {real_accuracy:.4f}")
print(f"Synthetic Model Accuracy: {synth_accuracy:.4f}")
print("Full QA report saved to output/quality_report.txt")
