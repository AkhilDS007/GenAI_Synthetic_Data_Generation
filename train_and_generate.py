import os
import pandas as pd
from sdv.metadata import SingleTableMetadata
from sdv.single_table import CTGANSynthesizer

print("Loading source data...")
real_data = pd.read_csv('data/clinical_encounters.csv')

# Ensure date columns are proper datetime objects
real_data['admission_date'] = pd.to_datetime(real_data['admission_date'])
real_data['discharge_date'] = pd.to_datetime(real_data['discharge_date'])

print("Configuring metadata...")         # PHASE 2: MODEL TRAINING

# Business Rule Enforcement: 
# We drop 'discharge_date' so the GAN doesn't hallucinate invalid time travel.
# We will regenerate it deterministically later based on length_of_stay.
train_data = real_data.drop(columns=['discharge_date'])

# Automatically detect metadata schema
metadata = SingleTableMetadata()
metadata.detect_from_dataframe(train_data)

# Special Handling for Identifiers:
# We must flag these as 'id' so the model doesn't treat them as categorical or numerical data.
# The synthesizer will generate fresh, fake IDs instead of memorizing real ones.
metadata.update_column(column_name='encounter_id', sdtype='id')
metadata.update_column(column_name='patient_id', sdtype='id')

print("Initializing CTGAN...")
# Configure CTGAN. Epochs set to 300 (adjust higher if quality score is low later)
synthesizer = CTGANSynthesizer(
    metadata,
    epochs=300,
    verbose=True
)

print("Training CTGAN model... (This may take a few minutes)")
synthesizer.fit(train_data)

# Save the trained model
os.makedirs("output", exist_ok=True)
synthesizer.save('output/ctgan_model.pkl')
print("Model saved successfully to output/ctgan_model.pkl")


print("Generating 10,000 synthetic rows...")              # PHASE 3: SYNTHETIC DATA GENERATION

synthetic_data = synthesizer.sample(num_rows=10000)

# Enforcing Referential Integrity (Business Rule)
# We calculate the synthetic discharge_date exactly as it should exist in reality.
print("Applying business rules (calculating valid discharge dates)...")
synthetic_data['discharge_date'] = synthetic_data['admission_date'] + pd.to_timedelta(synthetic_data['length_of_stay'], unit='D')

# Save the synthetic dataset
synthetic_data.to_csv('output/synthetic_encounters.csv', index=False)
print("Synthetic data saved to output/synthetic_encounters.csv")