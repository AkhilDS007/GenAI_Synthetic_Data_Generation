# Privacy-Safe Synthetic Healthcare Data Generation

## Project Overview

This project demonstrates the development of a privacy-safe synthetic healthcare data generation pipeline using **Python, SDV (Synthetic Data Vault), CTGAN, Pandas, and Scikit-Learn**.

The objective is to generate synthetic clinical encounter records that preserve the statistical characteristics and analytical utility of real healthcare data while minimizing the risk of exposing or re-identifying real patients.

The project follows a five-phase workflow:

1. **Source Data Preparation and Profiling**
2. **CTGAN Model Training with SDV**
3. **Synthetic Data Generation**
4. **Statistical Similarity and Utility Validation**
5. **Privacy Risk Assessment**

The final output is a synthetic healthcare dataset containing **at least 10,000 records**, accompanied by a quality and privacy assessment that supports an informed decision about whether the data is appropriate for external sharing.

---

# Business Challenge

## The Opportunity

Solstice Health Network has an opportunity to collaborate with external researchers and analytics vendors to uncover insights into population health and healthcare utilization.

These partners require detailed clinical data to perform meaningful analysis, develop analytical models, and test healthcare applications.

## The Roadblock

Healthcare data contains sensitive information that must be protected under applicable privacy policies, data-sharing agreements, and regulatory requirements.

Directly sharing real patient records creates risks associated with:

* Patient re-identification
* Exposure of sensitive healthcare information
* Unauthorized data disclosure
* Privacy and regulatory violations
* Accidental memorization of real patient records by machine learning models

## The Solution

This project implements a synthetic data generation pipeline.

Instead of sharing real clinical records, a **CTGAN model**, trained through the **Synthetic Data Vault (SDV)** framework, learns the statistical structure and relationships present in the source dataset and generates new synthetic records.

The generated records are designed to preserve useful statistical patterns while reducing the likelihood that an individual synthetic record corresponds directly to a real patient.

## Business Requirement

Before synthetic data is shared outside the organization, it must be evaluated for:

* **Statistical similarity**
* **Analytical utility**
* **Business-rule compliance**
* **Privacy risk**
* **Potential re-identification**
* **Near-duplicate records**

The final recommendation must clearly state whether the synthetic dataset is suitable for external sharing.

---

# End-to-End Architecture

```text
                    REAL CLINICAL DATA
                            │
                            ▼
              ┌──────────────────────────┐
              │ Phase 1: Data Profiling   │
              │                          │
              │ • Data Types             │
              │ • Distributions          │
              │ • Cardinality            │
              │ • Missingness             │
              │ • Column Relationships   │
              └────────────┬─────────────┘
                           │
                           ▼
              ┌──────────────────────────┐
              │ Column Treatment          │
              │                          │
              │ • Identifier Handling    │
              │ • Categorical Fields     │
              │ • Numeric Fields         │
              │ • Rare Categories        │
              │ • Missing Values         │
              └────────────┬─────────────┘
                           │
                           ▼
              ┌──────────────────────────┐
              │ Phase 2: SDV + CTGAN      │
              │                          │
              │ • Metadata Configuration │
              │ • Model Training         │
              │ • Training Assessment    │
              └────────────┬─────────────┘
                           │
                           ▼
              ┌──────────────────────────┐
              │ Phase 3: Synthetic Data   │
              │                          │
              │ Generate 10,000+ Rows    │
              │ Enforce Business Rules   │
              └────────────┬─────────────┘
                           │
                           ▼
              ┌──────────────────────────┐
              │ Phase 4: QA & Utility     │
              │                          │
              │ • Statistical Similarity │
              │ • Correlation            │
              │ • ML Utility             │
              └────────────┬─────────────┘
                           │
                           ▼
              ┌──────────────────────────┐
              │ Phase 5: Privacy          │
              │                          │
              │ • Near-Duplicate Check   │
              │ • Re-identification Risk │
              │ • External Sharing Test  │
              └────────────┬─────────────┘
                           │
                           ▼
                 ┌───────────────────┐
                 │ FINAL QA REPORT   │
                 │                   │
                 │ SAFE / NOT SAFE   │
                 │ FOR SHARING       │
                 └───────────────────┘
```

---

# Technology Stack

| Technology   | Purpose                                       |
| ------------ | --------------------------------------------- |
| Python       | Pipeline development and orchestration        |
| Pandas       | Data preparation and analysis                 |
| NumPy        | Numerical data generation                     |
| SDV          | Synthetic data generation framework           |
| CTGAN        | Generative model for tabular healthcare data  |
| Scikit-Learn | Machine learning utility and privacy analysis |
| Git / GitHub | Source control and project documentation      |

---

# Phase 1: Source Data Preparation and Profiling

Before training the CTGAN model, the source clinical encounter dataset is profiled to understand its structure and statistical characteristics.

The profiling process evaluates:

* Number of rows and columns
* Column data types
* Missing values
* Unique value counts
* Cardinality
* Numerical distributions
* Categorical distributions
* Relationships between fields
* Duplicate identifiers
* Business rules

Example relationships include the association between:

```text
Diagnosis Code
       │
       ▼
Length of Stay
```

This relationship is important because the synthetic dataset should preserve meaningful patterns present in the real clinical data.

## Identifier Handling

High-cardinality direct identifiers should not be treated as meaningful categorical variables.

Examples include:

* Social Security Numbers
* Names
* Phone numbers
* Direct patient identifiers

These fields should be removed before modeling when they are not required for synthetic data generation.

Primary keys such as:

* `patient_id`
* `encounter_id`
* `claim_id`

are treated separately from analytical attributes.

The objective is to prevent the CTGAN model from learning meaningless statistical patterns associated with unique identifiers.

## Categorical Variables

Categorical variables such as:

* `diagnosis_code`
* `payer_type`
* `encounter_status`

are modeled as categorical fields.

Rare categories require special consideration. Extremely rare categories may be grouped into an `Other` category where appropriate to reduce the possibility of memorization and leakage of rare conditions.

## Numerical Variables

Continuous and numerical variables are identified and modeled using appropriate SDV metadata.

Examples include:

* Claim amounts
* Length of stay
* Duration
* Other clinical measurements

## Missing Values

Missing values are profiled before training.

The project evaluates whether missingness itself represents meaningful information that should be preserved by the generative model rather than automatically replacing missing values with arbitrary defaults such as zero.

---

# Phase 2: CTGAN Model Training with SDV

The project uses **CTGAN (Conditional Tabular Generative Adversarial Network)** through the **Synthetic Data Vault (SDV)** library.

CTGAN is suitable for this project because healthcare datasets commonly contain a mixture of:

* Categorical variables
* Continuous variables
* Skewed numerical distributions
* Rare categorical values
* Complex relationships between fields

## Model Configuration

The CTGAN model is configured using metadata derived from the source dataset.

The metadata defines:

* Numerical fields
* Categorical fields
* Identifier fields
* Data types
* Constraints

The model is trained using the prepared clinical encounter dataset.

## Training Adequacy

A generative model does not have a simple accuracy metric comparable to a traditional classification model.

Therefore, training adequacy is evaluated using multiple signals, including:

* Generator behavior
* Discriminator behavior
* Training loss stabilization
* Synthetic sample quality
* SDV quality evaluation
* Preservation of important data relationships

The model is considered sufficiently trained when the generated data demonstrates stable and acceptable quality according to the project's predefined validation criteria.

---

# Phase 3: Synthetic Data Generation

After training, the CTGAN model generates at least:

```text
10,000 Synthetic Clinical Records
```

The generated data is saved separately from the original dataset.

Example:

```text
data/
├── real/
│   └── clinical_encounters.csv
│
└── synthetic/
    └── synthetic_clinical_encounters.csv
```

The synthetic dataset is then validated against business rules.

## Business Rule Validation

Generative models do not automatically guarantee that every generated record respects real-world business logic.

For example:

```text
discharge_date >= admission_date
```

A synthetic record could potentially violate this rule if the model generates the two fields independently.

Therefore, generated records are checked for business-rule violations.

The project applies constraint-based handling where appropriate and identifies or rejects records that violate required rules.

Example validation:

```text
Admission Date
       │
       ▼
Discharge Date
       │
       ├── Valid → Keep
       │
       └── Invalid → Reject / Resample / Correct
```

Other validation checks may include:

* Valid diagnosis codes
* Valid categorical values
* Non-negative numerical values
* Valid identifier formats
* Referential integrity

---

# Phase 4: Statistical Similarity and Utility Validation

The synthetic dataset must be statistically similar enough to the real dataset to remain useful for analytics and research.

A QA report compares the real and synthetic datasets.

## 4.1 Univariate Distribution Analysis

Key fields are compared individually.

For continuous variables, the project uses methods such as:

* Kolmogorov-Smirnov (KS) testing
* Distribution comparisons

For categorical variables, the project uses:

* Category frequency comparisons
* Total Variation Distance (TVD)

The goal is to determine whether the synthetic data preserves the major distributions observed in the source dataset.

## 4.2 Bivariate and Association Analysis

Relationships between variables are also evaluated.

For example:

```text
Diagnosis Code
      │
      ▼
Length of Stay
```

Correlation and association analysis is performed to determine whether relationships observed in the real dataset are preserved in the synthetic dataset.

The project targets a predefined acceptable similarity margin for important relationships.

## 4.3 Machine Learning Utility Test

Statistical similarity alone does not guarantee analytical usefulness.

Therefore, a machine learning utility test is performed.

The general methodology is:

```text
REAL DATA
    │
    ├── Training Set ──► ML Model A
    │
    └── Real Test Set ──► Evaluation
                              │
                              ▼
                         Performance A


SYNTHETIC DATA
    │
    └── Training Set ──► ML Model B
                              │
                              ▼
                         Real Test Set
                              │
                              ▼
                         Performance B
```

The performance of models trained on real and synthetic data is compared using an appropriate metric such as:

* Accuracy
* Precision
* Recall
* F1-score
* ROC-AUC
* RMSE

The project uses the difference between real-trained and synthetic-trained model performance as an indicator of synthetic data utility.

---

# Phase 5: Privacy Risk Assessment

The final phase evaluates whether the synthetic data could expose information about individuals represented in the real dataset.

The primary concern is whether synthetic records are:

* Exact matches to real records
* Near-duplicates of real records
* Suspiciously close to real records
* Likely to reveal sensitive combinations of attributes

## Distance to Closest Record (DCR)

The project uses a Distance to Closest Record approach to assess the similarity between synthetic and real records.

The process can include:

1. Selecting relevant quasi-identifiers
2. Encoding categorical variables
3. Scaling numerical variables
4. Calculating distances
5. Finding the nearest real record for each synthetic record
6. Identifying suspiciously close matches

Example quasi-identifiers may include:

* Age
* Gender
* Geographic information
* Diagnosis
* Other non-direct identifiers

The objective is to identify whether the synthetic dataset contains records that are suspiciously similar to actual records.

## Privacy Threshold

A predefined privacy threshold is established before evaluating the dataset.

For internal testing and analytical use, the project uses a strict threshold for exact matches on selected quasi-identifiers.

The final privacy assessment should report:

* Number of exact matches
* Percentage of exact matches
* Minimum synthetic-to-real distance
* Distribution of nearest-neighbor distances
* Number of suspicious near-duplicates

---

# External Data-Sharing Decision

The final decision must balance:

```text
             DATA UTILITY
                  ▲
                  │
                  │
                  │
                  └──────────────► PRIVACY
```

A dataset should only be considered for external sharing when:

* Statistical similarity is acceptable
* Important relationships are preserved
* ML utility is sufficient
* Business rules are satisfied
* No unacceptable near-duplicate risk is detected
* Privacy thresholds are satisfied

The privacy standard should become stricter when sharing data with a less trusted external party.

For higher-risk sharing scenarios, additional techniques may be considered, including:

* Stronger privacy thresholds
* Additional suppression
* More aggressive generalization
* Differential privacy
* Additional human review
* Contractual and governance controls

---

# Project Structure

```text
synthetic_clinical_data/
│
├── data/
│   ├── real/
│   │   └── clinical_encounters.csv
│   │
│   └── synthetic/
│       └── synthetic_clinical_encounters.csv
│
├── src/
│   ├── phase1_profiling.py
│   ├── phase2_ctgan_training.py
│   ├── phase3_generation.py
│   ├── phase4_validation.py
│   └── phase5_privacy.py
│
├── models/
│   └── ctgan_model.pkl
│
├── reports/
│   ├── data_profile_report.html
│   ├── statistical_qa_report.html
│   └── privacy_risk_report.html
│
├── notebooks/
│   └── synthetic_data_analysis.ipynb
│
├── run_pipeline.py
├── requirements.txt
└── README.md
```

---

Example dependencies:

```text
pandas
numpy
sdv
scikit-learn
scipy
matplotlib
seaborn

---

#  Quality Gates

The project uses quality gates to determine whether the synthetic dataset is acceptable.

| Validation Area           | Objective                               |
| ------------------------- | --------------------------------------- |
| Data Profiling            | Understand the source dataset           |
| CTGAN Training            | Confirm adequate model training         |
| Synthetic Volume          | Generate at least 10,000 records        |
| Business Rules            | Ensure generated records are valid      |
| Statistical Similarity    | Preserve important distributions        |
| Relationship Preservation | Preserve key field associations         |
| ML Utility                | Demonstrate analytical usefulness       |
| Privacy                   | Detect exact and near-duplicate records |
| Governance                | Make an explicit sharing recommendation |

---

# Privacy and Governance Principles

Synthetic data should not automatically be assumed to be private simply because it is generated by a machine learning model.

The project therefore follows a defense-in-depth approach:

```text
Source Data
     │
     ▼
Remove / Handle Direct Identifiers
     │
     ▼
Train CTGAN
     │
     ▼
Generate Synthetic Data
     │
     ▼
Business Rule Validation
     │
     ▼
Statistical QA
     │
     ▼
ML Utility Assessment
     │
     ▼
Privacy Risk Assessment
     │
     ▼
Governance Review
     │
     ▼
External Sharing Decision
```

The final sharing decision must be based on measured evidence from the QA and privacy reports rather than assuming that all synthetic data is automatically risk-free.

---

# Key Project Outcomes

This project demonstrates an end-to-end approach for generating and evaluating synthetic healthcare data.

The implementation covers:

* Healthcare data profiling
* Synthetic data generation
* CTGAN model training
* SDV metadata management
* Business-rule validation
* Statistical similarity assessment
* Machine learning utility evaluation
* Privacy risk analysis
* Near-duplicate detection
* External data-sharing governance

The resulting pipeline provides a repeatable framework for determining whether synthetic healthcare data is sufficiently useful for analytical purposes while maintaining an acceptable privacy risk profile.

---

#  Final Recommendation Framework

The final QA report should conclude with one of the following recommendations: APPROVED FOR EXTERNAL SHARING
---

# Future Enhancements

Potential future improvements include:

* Differential Privacy
* Automated privacy risk scoring
* Automated CI/CD quality gates
* Experiment tracking for CTGAN models
* Model versioning
* Synthetic data drift monitoring
* Automated HTML dashboards
* Additional re-identification attack simulations
* Secure synthetic data publishing workflows

---

# Project Summary

This project demonstrates how modern generative AI techniques can be applied to healthcare data engineering and analytics while incorporating statistical validation and privacy risk assessment.

The core principle is:

> **Synthetic data should be evaluated for both utility and privacy before it is considered suitable for external use.**

The project combines **SDV and CTGAN** for synthetic data generation with statistical analysis, machine learning utility testing, business-rule validation, and privacy risk assessment to create an evidence-based framework for synthetic healthcare data sharing.
