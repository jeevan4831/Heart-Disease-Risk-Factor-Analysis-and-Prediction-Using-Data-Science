# Heart Disease Risk Factor Analysis and Prediction Using Data Science

## Academic Details
- **College:** Maharaja Institute of Technology Mysore
- **Department:** Computer Science and Engineering (Artificial Intelligence)
- **Course:** Data Science (`M23BCA503`)
- **Semester:** V Semester
- **Academic Year:** 2026–2027

## Team Members
- Member 1: [Name] — [USN]
- Member 2: [Name] — [USN]

## Problem Statement
Cardiovascular diseases are a leading cause of morbidity and mortality worldwide. Clinical and lifestyle risk factors—such as age, sex, systolic and diastolic blood pressure, total cholesterol, body mass index (BMI), casual glucose, diabetes status, blood pressure medication, and smoking habits—are closely associated with coronary heart disease (CHD). This project applies an end-to-end Data Science workflow to historical Framingham Heart Study examination records to analyze cardiovascular risk factors and evaluate machine learning baselines for predicting **observed-follow-up incident (newly developed) CHD** among participants free of CHD at baseline.

## Project Objectives
1. Collect and inspect the original Framingham Heart Study dataset while preserving raw data integrity.
2. Construct a verified baseline cohort free of prevalent CHD (`PERIOD == 1` and `PREVCHD == 0`) without generating synthetic records or leaking future information.
3. Perform descriptive and inferential statistical analysis (Mann–Whitney U, Welch's t-test, Chi-square, Pearson/Spearman correlations).
4. Visualize risk-factor distributions, group differences, bivariate relationships, and correlations (`04_Visualizations/`).
5. Conduct leakage-free feature engineering and statistical feature selection strictly on training splits.
6. Train Logistic Regression, Decision Tree, and Random Forest models using balanced class weights inside Scikit-learn preprocessing pipelines.
7. Evaluate models objectively on a held-out test set using Accuracy, Precision, Recall, F1-score, Confusion Matrix, and ROC-AUC (`05_Model_Results/`).
8. Interpret model behavior, risk-factor associations, and limitations responsibly.

## Dataset Description & Source
- **Dataset Name:** Framingham Heart Study Dataset (Longitudinal Teaching Dataset)
- **Original Source Platform:** [AIKosh — Framingham Heart Study Dataset](https://aikosh.indiaai.gov.in/home/datasets/details/framingham_heart_study_dataset.html)
- **Variable Documentation Reference:** [NHLBI BioLINCC FHS Teaching Longitudinal Data Documentation (2021a)](https://biolincc.nhlbi.nih.gov/media/teachingstudies/FHS_Teaching_Longitudinal_Data_Documentation_2021a.pdf)
- **Raw Dataset (`01_Dataset/raw_dataset.csv`):** `11,627` longitudinal rows × `39` columns across `4,434` unique participants (`PERIOD` 1, 2, 3), preserved unchanged.
- **Prepared Baseline Cohort (`01_Dataset/cleaned_dataset.csv`):** `4,240` unique baseline participants (`PERIOD == 1`, `PREVCHD == 0`) × `14` columns (`13` baseline predictors + `INCIDENT_CHD` target).
  - `INCIDENT_CHD = 1`: `1,046` participants (`24.67%`) with recorded incident CHD during available follow-up (up to ~`24.0` years).
  - `INCIDENT_CHD = 0`: `3,194` participants (`75.33%`) with no recorded CHD event during available follow-up.
  - Missing baseline predictor values (`GLUCOSE`: `388`, `educ`: `105`, `BPMEDS`: `53`, `TOTCHOL`: `50`, `CIGPDAY`: `29`, `BMI`: `19`, `HEARTRTE`: `1`) are intentionally retained in `cleaned_dataset.csv` and imputed strictly inside training-fitted Scikit-learn pipelines.

## Key Implemented Results (Held-Out Test Set, `n = 848`)
All three classifiers were trained on the stratified `80%` training split (`3,392` participants) with `class_weight="balanced"` and `random_state=42`:

| Model | Test Accuracy | Test Precision | Test Recall | Test F1-Score | Test ROC-AUC | Train ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| **Logistic Regression** *(Best Baseline)* | **0.6509** | **0.3821** | 0.6746 | **0.4879** | **0.7020** | 0.7088 |
| **Random Forest** | 0.6462 | 0.3725 | 0.6364 | 0.4700 | 0.6870 | 0.8558 |
| **Decision Tree** | 0.5059 | 0.3070 | **0.7990** | 0.4436 | 0.6449 | 0.7287 |

## Project Directory Structure
```text
Heart_Disease_Project/
├── 01_Dataset/
│   ├── raw_dataset.csv
│   ├── cleaned_dataset.csv
│   └── dataset_source.txt
├── 02_Jupyter_Notebooks/
│   ├── 01_Problem_Definition_and_Data_Collection.ipynb
│   ├── 02_Data_Preparation.ipynb
│   ├── 03_Statistical_Analysis.ipynb
│   ├── 04_Exploratory_Data_Analysis.ipynb
│   ├── 05_Feature_Engineering_and_Selection.ipynb
│   ├── 06_Machine_Learning.ipynb
│   ├── 07_Model_Evaluation.ipynb
│   └── 08_Interpretation_and_Conclusion.ipynb
├── 03_Source_Code/
│   ├── data_preprocessing.py
│   ├── visualization.py
│   └── model_training.py
├── 04_Visualizations/
│   ├── histograms.png
│   ├── boxplots.png
│   ├── scatterplots.png
│   └── correlation_heatmap.png
├── 05_Model_Results/
│   ├── evaluation_metrics.csv
│   ├── model_results.txt
│   └── trained_models.joblib
├── 06_Project_Report/
│   ├── Mini_Project_Report.pdf
│   └── Mini_Project_Report.docx
├── 07_Presentation/
│   └── Mini_Project_Presentation.pptx
├── README.md
└── requirements.txt
```

## Software Requirements & Installation
- Python `3.13+`
- Dependencies listed in `requirements.txt` (`pandas`, `numpy`, `scipy`, `matplotlib`, `seaborn`, `scikit-learn`, `joblib`, `jupyter`, `notebook`, `ipykernel`, `nbformat`, `nbconvert`, `python-docx`, `python-pptx`).

Install dependencies from the project root:
```bash
pip install -r requirements.txt
```

## How to Run the Project
1. Open a terminal in `Heart_Disease_Project/` and launch Jupyter Notebook:
   ```bash
   python -m notebook
   ```
   *(If `jupyter` is on your system `PATH`, `jupyter notebook` also works.)*
2. Open `02_Jupyter_Notebooks/` and execute notebooks `01` through `08` in sequential order (`01_Problem_Definition_and_Data_Collection.ipynb` → `08_Interpretation_and_Conclusion.ipynb`).
3. Alternatively, test the reusable Python modules directly:
   ```bash
   python 03_Source_Code/data_preprocessing.py
   python 03_Source_Code/model_training.py
   ```

## Expected Outputs
- `01_Dataset/cleaned_dataset.csv` (`4,240 × 14` prepared baseline cohort)
- `04_Visualizations/` (`histograms.png`, `boxplots.png`, `scatterplots.png`, `correlation_heatmap.png`)
- `05_Model_Results/` (`trained_models.joblib`, `evaluation_metrics.csv`, `model_results.txt`)
- `06_Project_Report/` and `07_Presentation/` (final report & slides once generated)

> **Educational & Medical Disclaimer:** This project predicts **observed-follow-up incident CHD** (not fixed 10-year risk) using historical observational data. Statistical associations do not prove causation. This software is strictly for academic learning and is **not** a clinically validated diagnostic or treatment tool.
