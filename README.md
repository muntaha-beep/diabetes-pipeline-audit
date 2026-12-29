# Auditing Our Own Diabetes Prediction Pipeline

Analysis code for the paper "Auditing Our Own Diabetes Prediction Pipeline: Data Artefacts,
Resampling Leakage, and Duplicate Records in Two Public Datasets".

## Files
- `final_audit.py`: analysis script
- `final_results.csv`: results reported in the paper
- `requirements.txt`: package versions

## Data
The datasets are not included here. Download them from:
- Kaggle Diabetes prediction dataset: https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset
  (`diabetes_prediction_dataset.csv`)
- UCI Early Stage Diabetes Risk Prediction: https://doi.org/10.24432/C5VG8H
  (`diabetes_data_upload.csv`)

Place both files in the same folder as the script.

## Run
    pip install -r requirements.txt
    python final_audit.py
