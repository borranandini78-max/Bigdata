# Chicago Crime Analysis — PySpark ML Pipeline

## Project Overview

This project builds an end-to-end machine learning pipeline to predict **crime arrests** in Chicago using the [City of Chicago Crimes Dataset](https://data.cityofchicago.org/resource/ijzp-q8t2.csv). It is implemented entirely in **PySpark** on **Google Colab**, covering data ingestion, feature engineering, model training, and evaluation.

---

## Project Structure

```
ChicagoCrime_Project/
├── Data_Ingestion.ipynb          # Step 1 — Data download, cleaning, lineage tracking
├── Feature_Engineering.ipynb     # Step 2 — Feature creation, encoding, scaling, PCA
├── Model_Evaluation.ipynb        # Step 3 — Model training and evaluation
└── /content/drive/MyDrive/ChicagoCrime_Project/
    ├── chicago_crime_clean.csv   # Cleaned dataset (output of Step 1)
    ├── train_data.csv            # Training split (output of Step 2)
    ├── test_data.csv             # Test split (output of Step 2)
    ├── model_results.csv         # Model metrics summary
    └── model_comparison.csv      # Final comparison table
```

---

## Notebooks

### 1. Data Ingestion (`Data_Ingestion.ipynb`)

- Downloads up to **500,000 rows** from the Chicago Open Data API
- Converts the Pandas DataFrame into a PySpark DataFrame
- Performs null analysis across all columns
- Cleaning steps:
  - Drops high-null columns: `ward`, `community_area` (>50% nulls)
  - Drops rows with null coordinates (`x_coordinate`, `y_coordinate`, `latitude`, `longitude`, `location`)
  - Fills `location_description` nulls with `"UNKNOWN"`
  - Parses `date` into a proper timestamp
  - Extracts `hour`, `month`, `day_of_week` from the timestamp
- Implements **data lineage tracking** (logs row/column counts at every transformation stage)
- Implements **error handling** with retry logic, safe transforms, and DataFrame validation
- Saves cleaned data to Google Drive as `chicago_crime_clean.csv`
- Demonstrates **partitioning by year** and performance comparison

### 2. Feature Engineering (`Feature_Engineering.ipynb`)

- Loads cleaned data from Google Drive
- Creates new features:
  - `hour`, `month`, `day_of_week`, `quarter`
  - `is_weekend` — 1 if Saturday/Sunday
  - `is_night` — 1 if hour between 20–23 or 0–6
  - `crime_severity` — 0 (Low), 1 (Medium), 2 (High) based on crime type
  - `arrest_label` — binary target (0/1)
  - `domestic_label` — binary domestic flag
- Categorical encoding with `StringIndexer` + `OneHotEncoder` for `primary_type`, `location_description`, `description`, `fbi_code`
- Assembles a feature vector using `VectorAssembler` (15 features)
- Applies **StandardScaler** and **MinMaxScaler**
- Reduces dimensionality with **PCA** (15 → 8 components)
- Computes correlation matrix for feature selection
- Handles class imbalance via:
  - Class weights (used for training)
  - Undersampling
  - Oversampling
- Custom `CrimeFeatureTransformer` adds: `is_rush_hour`, `season`, `high_crime_district`, `beat_crime_rate`
- Saves 80/20 train/test split to Google Drive

### 3. Model Evaluation (`Model_Evaluation.ipynb`)

- Loads train/test data from Google Drive
- Rebuilds feature vector from 15 engineered features
- Trains and evaluates 4 models:
  | Model | AUC-ROC | Accuracy | F1 Score | Train Time |
  |---|---|---|---|---|
  | Random Forest | 0.7457 | 0.7656 | 0.7287 | 230.75s |
  | **Gradient Boosted Trees** | **0.7607** | **0.7735** | **0.7493** | 495.91s |
  | Linear SVM | 0.6259 | 0.7257 | 0.6104 | 337.36s |
  | MLP Neural Network | 0.5654 | 0.7274 | 0.6212 | 205.62s |
- Generates:
  - Confusion matrices for all models
  - ROC curves with AUC
  - Precision-Recall curves
  - Feature importance chart (Random Forest)
  - Learning curves (train vs. test accuracy vs. data fraction)
  - Bar chart comparison of Accuracy / F1 / AUC across all models
- Saves all predictions and comparison results to Google Drive

**Best Model: Gradient Boosted Trees** — highest AUC-ROC (0.7607), Accuracy (0.7735), and F1 Score (0.7493).

---

## Target Variable

- **`arrest_label`** — Binary classification target
  - `1` = Arrest was made
  - `0` = No arrest

---

## Feature Set (15 Features)

| Feature | Description |
|---|---|
| `hour` | Hour of crime (0–23) |
| `month` | Month (1–12) |
| `day_of_week` | Day of week (1=Sun, 7=Sat) |
| `quarter` | Quarter (1–4) |
| `is_weekend` | 1 if Saturday or Sunday |
| `is_night` | 1 if hour between 20–23 or 0–6 |
| `is_rush_hour` | 1 if hour 7–9 or 16–19 |
| `season` | 0=Winter, 1=Spring, 2=Summer, 3=Fall |
| `crime_severity` | 0=Low, 1=Medium, 2=High |
| `beat` | Police beat number |
| `district` | Police district number |
| `high_crime_district` | 1 if district in [1–5] |
| `beat_crime_rate` | Normalized crime count per beat |
| `latitude` | Crime location latitude |
| `longitude` | Crime location longitude |

---

## Data Source

- **API**: [Chicago Open Data Portal](https://data.cityofchicago.org/resource/ijzp-q8t2.csv)
- **Rows Fetched**: Up to 500,000
- **Format**: CSV via REST API (`$limit`, `$offset`, `$order` params)

---

## How to Run

> All notebooks are designed for **Google Colab**.

1. Open each notebook in Google Colab in order:
   - `Data_Ingestion.ipynb` → `Feature_Engineering.ipynb` → `Model_Evaluation.ipynb`
2. Mount your Google Drive when prompted
3. Ensure the Drive folder `MyDrive/ChicagoCrime_Project/` exists (created automatically)
4. Run all cells top to bottom
5. Each notebook saves its output to Google Drive for the next notebook to consume

---

## Notes

- PySpark runs in local mode within Colab (no external cluster needed)
- `spark.sql.shuffle.partitions` is set to `16` to suit ~500k rows
- Adaptive Query Execution (`spark.sql.adaptive.enabled`) is enabled for performance
- Class imbalance is handled via class weights applied during training
