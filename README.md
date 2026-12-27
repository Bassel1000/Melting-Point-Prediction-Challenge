<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./.github/assets/banner-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="./.github/assets/banner-light.svg" />
  <img alt="MELTING POINT ML — Neo-Pharaonic Cyber-Cartouche" src="./.github/assets/banner-dark.svg" width="100%" />
</picture>

<br />

![Python](https://img.shields.io/badge/Python-RDKit%20%26%20GBDT-0d1017?style=for-the-badge&labelColor=d4a843&logoColor=0d1017&logo=python)
![Chemistry](https://img.shields.io/badge/Chemistry-QSPR%20Modeling-0d1017?style=for-the-badge&labelColor=d4a843&logoColor=0d1017&logo=jupyter)
[![Kaggle](https://img.shields.io/badge/Kaggle-Challenge-0d1017?style=for-the-badge&labelColor=d4a843&logoColor=0d1017&logo=kaggle)](https://www.kaggle.com/basselashraf)
[![Portfolio](https://img.shields.io/badge/Portfolio-bassel1000.github.io-0d1017?style=for-the-badge&labelColor=d4a843&logoColor=0d1017&logo=google-chrome)](https://bassel1000.github.io/)

<br />

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./.github/assets/plaque-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="./.github/assets/plaque-light.svg" />
  <img alt="Molecular property prediction pipeline combining RDKit descriptors and gradient-boosted ensembles for chemical melting point estimation." src="./.github/assets/plaque-dark.svg" width="100%" />
</picture>

<p>
  <a href="#problem-overview"><b>I · Problem Overview</b></a> ·
  <a href="#approach-pipeline"><b>II · Approach</b></a> ·
  <a href="#results"><b>III · Results</b></a> ·
  <a href="#technologies-used"><b>IV · Technologies Used</b></a> ·
  <a href="#how-to-run"><b>V · How to Run</b></a>
</p>

</div>

<br />

<a id="problem-overview"></a>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./.github/assets/sec-problem-overview-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="./.github/assets/sec-problem-overview-light.svg" />
  <img alt="I · Problem Overview" src="./.github/assets/sec-problem-overview-dark.svg" width="100%" />
</picture>

This repository contains my solution for the **Kaggle Melting Point Prediction Challenge**, where the goal is to predict the melting point (Tm) of organic molecules using engineered molecular features.

🔗 **Kaggle Competition:**  
https://www.kaggle.com/competitions/melting-point

🔗 **Kaggle Notebook:**  
https://www.kaggle.com/code/basselashraf/melting-point-prediction-challenge

Accurately predicting the melting point of organic compounds is an important task in materials science and chemistry.  
In this competition, the objective is to build a regression model that predicts melting points based on **group contribution and molecular descriptors**.

- **Task:** Regression  
- **Target:** Melting Point (Tm)  
- **Evaluation Metric:** Mean Absolute Error (MAE) *(lower is better)*

<br />

<a id="approach-pipeline"></a>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./.github/assets/sec-approach-pipeline-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="./.github/assets/sec-approach-pipeline-light.svg" />
  <img alt="II · Approach & Pipeline" src="./.github/assets/sec-approach-pipeline-dark.svg" width="100%" />
</picture>

The solution follows a structured end-to-end machine learning workflow:

### 1️⃣ Data Loading
- Loaded training and test datasets provided by Kaggle
- Performed initial sanity checks and inspection

### 2️⃣ Exploratory Data Analysis (EDA)
- Analyzed feature distributions
- Identified missing values and outliers
- Examined correlations with the target variable

### 3️⃣ Feature Engineering & Preparation
- Handled missing values
- Feature scaling where necessary
- Created additional engineered features to improve model performance

### 4️⃣ Model Training
Multiple regression models were trained and evaluated, including:

- **XGBoost Regressor**
- **LightGBM Regressor**
- **Random Forest Regressor**
- **Gradient Boosting Regressor**
- **Ridge Regression**

### 5️⃣ Hyperparameter Optimization
- Used **Optuna** for automated hyperparameter tuning
- Optimized models directly against **MAE**

### 6️⃣ Stacking Ensemble
- Combined multiple strong base learners
- Used a meta-model to improve generalization
- Achieved better performance than individual models

### 7️⃣ Advanced Feature Engineering & Deeper Optimization
- Iterative feature refinement
- Further tuning of ensemble components

<br />

<a id="results"></a>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./.github/assets/sec-results-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="./.github/assets/sec-results-light.svg" />
  <img alt="III · Results" src="./.github/assets/sec-results-dark.svg" width="100%" />
</picture>

- **Metric:** Mean Absolute Error (MAE)
- Stacking ensemble significantly outperformed single models
- Final predictions submitted to Kaggle leaderboard

*(Exact score may vary depending on the notebook version.)*

<br />

<a id="technologies-used"></a>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./.github/assets/sec-technologies-used-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="./.github/assets/sec-technologies-used-light.svg" />
  <img alt="IV · Technologies Used" src="./.github/assets/sec-technologies-used-dark.svg" width="100%" />
</picture>

- **Python**
- **NumPy / Pandas**
- **Scikit-learn**
- **XGBoost**
- **LightGBM**
- **Optuna**
- **Matplotlib / Seaborn**

<br />

<a id="how-to-run"></a>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./.github/assets/sec-how-to-run-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="./.github/assets/sec-how-to-run-light.svg" />
  <img alt="V · How to Run" src="./.github/assets/sec-how-to-run-dark.svg" width="100%" />
</picture>

1. Clone the repository:
   ```bash
   git clone https://github.com/Bassel1000/melting-point-prediction.git
   ```
2. Install dependencies:
   ```bash
   pip install numpy pandas scikit-learn xgboost lightgbm optuna matplotlib seaborn
   ```
3. Open the notebook:
   ```bash
   jupyter notebook melting-point-prediction-challenge.ipynb
   ```

<br />

<div align="center">

<a href="https://bassel1000.github.io/">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./.github/assets/footer-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="./.github/assets/footer-light.svg" />
    <img alt="Crafted in Egypt · bassel1000.github.io" src="./.github/assets/footer-dark.svg" width="100%" />
  </picture>
</a>

</div>
