# CreditWise Loan System

<p align="center">
	<img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python Badge" />
	<img src="https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="Scikit-learn Badge" />
	<img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="Pandas Badge" />
	<img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy Badge" />
	<img src="https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white" alt="Jupyter Badge" />
</p>

<p align="center">
	End-to-end supervised machine learning pipeline for loan approval prediction.
</p>

---

##  Overview

CreditWise Loan System is an end-to-end supervised machine learning project designed to predict whether a loan application will be approved based on applicant profile and financial information.

The business objective is to help lending teams make faster, more consistent, and data-driven approval decisions while reducing manual review effort and improving risk screening. The project covers the full workflow from raw data loading through preprocessing, feature engineering, model training, model comparison, and final prediction.

<details>
<summary><strong>Why this project matters</strong></summary>

- Supports faster credit decisioning.
- Helps standardize loan approval decisions.
- Demonstrates a complete supervised ML workflow suitable for hiring managers and recruiters.
- Provides a foundation for future production deployment.

</details>

##  Features

- Data loading and initial inspection with Pandas.
- Exploratory Data Analysis for distribution and relationship discovery.
- Data cleaning and missing value handling.
- Feature engineering to improve predictive signal.
- Encoding of categorical variables.
- Feature scaling for distance-based and linear models.
- Train-test split for unbiased model evaluation.
- Model training using Logistic Regression, K-Nearest Neighbors, and Gaussian Naive Bayes.
- Performance evaluation using Accuracy, Precision, Recall, F1 Score, Confusion Matrix, and Classification Report.
- Model comparison and final prediction pipeline.

##  Dataset

The project uses a structured tabular dataset named [loan_approval_data.csv](loan_approval_data.csv) containing applicant and loan-related attributes.

- Target variable: `Loan_Approved`
- Feature types: numerical and categorical
- Example feature groups: income, credit score, debt-to-income ratio, savings, employment status, marital status, loan purpose, property area, gender, employer category, and education level

<details>
<summary><strong>Expected column categories</strong></summary>

- Identifier fields: `Applicant_ID` or similar unique record key
- Numerical fields: income, savings, credit score, debt-to-income ratio, and other financial indicators
- Categorical fields: employment status, marital status, gender, property area, loan purpose, employer category, and education level
- Binary target field: `Loan_Approved`

</details>

##  Project Structure

```text
CreditWise-Loan-System/
├── CODE.ipynb
├── loan_approval_data.csv
├── LICENSE
├── README.md
└── requirements.txt
```

##  Workflow

1. **Data Loading** - Import the dataset into a Pandas DataFrame and inspect its structure.
2. **Exploratory Data Analysis** - Study target balance, feature distributions, and feature relationships.
3. **Data Cleaning** - Remove irrelevant fields such as unique identifiers and prepare the dataset for modeling.
4. **Missing Value Handling** - Impute numerical values with the mean and categorical values with the most frequent value.
5. **Feature Engineering** - Create derived features such as squared transformations for important numerical variables.
6. **Encoding Categorical Features** - Apply label encoding and one-hot encoding to convert categories into model-ready numeric features.
7. **Feature Scaling** - Standardize numeric inputs to improve model stability, especially for Logistic Regression and KNN.
8. **Train-Test Split** - Separate data into training and testing subsets to measure generalization performance.
9. **Model Training** - Fit multiple classifiers on the transformed training data.
10. **Hyperparameter Tuning** - Use tuning where applicable to improve model performance.
11. **Model Evaluation** - Measure performance on the test set using classification metrics.
12. **Model Comparison** - Compare results across different algorithms to identify the strongest candidate.
13. **Final Prediction Pipeline** - Use the selected model and preprocessing pipeline to generate loan approval predictions.

##  Exploratory Data Analysis

The notebook performs a focused EDA to understand both the target distribution and the behavior of important financial features.

Visualizations used include:

- Pie chart for the loan approval class distribution.
- Histogram for applicant income distribution.
- Box plots comparing approved vs. rejected loans across key numerical variables.
- Histogram with hue for credit score separation by target class.
- Correlation heatmap for numeric feature relationships.

Key insights typically surfaced by this EDA stage include:

- Whether the dataset is class-balanced or imbalanced.
- Which financial indicators are most strongly associated with loan approval.
- Whether outliers or skewed distributions may affect model performance.
- Which features appear redundant or highly correlated.

##  Data Preprocessing

The preprocessing pipeline is designed to convert raw customer records into a clean, model-ready dataset.

### Missing Value Treatment

- Numerical features are imputed using the mean strategy.
- Categorical features are imputed using the most frequent value.
- This preserves as much training data as possible and avoids dropping useful records.

### Encoding

- `LabelEncoder` is used for ordered or binary-style categorical fields such as education level and the target label.
- `OneHotEncoder` is used for nominal categorical fields such as employment status, marital status, loan purpose, property area, gender, and employer category.

### Scaling

- `StandardScaler` is used to normalize feature distributions.
- Scaling is especially important for KNN and Logistic Regression because both methods are sensitive to feature magnitude.

### Feature Engineering

- Derived features such as squared terms are added to capture non-linear relationships.
- Irrelevant identifier columns are removed to reduce noise.
- Selected original fields may be removed after transformation if engineered versions carry more signal.

##  Models Used

### Logistic Regression

Logistic Regression is a strong baseline classifier for binary prediction tasks.

Advantages:

- Fast to train and easy to interpret.
- Works well as a benchmark for structured tabular data.
- Produces probabilistic outputs useful for decision thresholds.

Why it was chosen:

- It provides a reliable starting point for loan approval classification and helps establish a clear baseline before testing more flexible models.

### K-Nearest Neighbors (KNN)

KNN classifies a sample by comparing it with the nearest training examples in feature space.

Advantages:

- Simple and intuitive non-parametric method.
- Can capture local patterns that linear models may miss.
- Effective when the data is scaled properly.

Why it was chosen:

- It offers a useful comparison against linear and probabilistic models and is a practical choice for understanding local similarity patterns in customer profiles.

### Gaussian Naive Bayes

Gaussian Naive Bayes is a probabilistic classifier based on feature independence assumptions and Gaussian-distributed numeric variables.

Advantages:

- Extremely fast and lightweight.
- Works well as a compact benchmark for tabular classification.
- Performs well when feature distributions are approximately Gaussian.

Why it was chosen:

- It provides a fast probabilistic baseline and helps evaluate whether the dataset has separable structure that can be learned under a simple conditional independence assumption.

##  Model Evaluation

The models are compared using standard classification metrics on the test set.

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| Logistic Regression | TBD | TBD | TBD | TBD |
| K-Nearest Neighbors | TBD | TBD | TBD | TBD |
| Gaussian Naive Bayes | TBD | TBD | TBD | TBD |

<details>
<summary><strong>Additional evaluation artifacts</strong></summary>

- Confusion matrix for each model.
- Classification report for class-wise performance.
- Side-by-side model comparison table.

</details>

##  Installation

```bash
git clone <repo_url>
cd CreditWise-Loan-System
pip install -r requirements.txt
```

##  Usage

1. Open `CODE.ipynb` in Jupyter Notebook, JupyterLab, or VS Code.
2. Run the notebook cells in order from top to bottom.
3. Review the EDA outputs, preprocessing steps, model metrics, and comparison results.
4. Use the final trained pipeline to generate predictions for new loan applications.

If you prefer a script-based workflow, you can export the notebook to Python and run the resulting file in the same environment.

##  Results

The final performance depends on the dataset split and preprocessing choices. In the current notebook, multiple models are trained and evaluated so the strongest performer can be selected based on the test-set metrics.

Recommended result statement for the finished project:

- Best-performing model: `TBD`
- Primary selection criterion: highest balanced classification performance on the held-out test set
- Business takeaway: the selected model provides an automated decision-support baseline for loan approval screening

##  Future Improvements

- Add XGBoost for stronger gradient-boosted performance.
- Add Random Forest for robust ensemble comparison.
- Integrate Explainable AI using SHAP for feature-level transparency.
- Build a Flask or FastAPI inference endpoint.
- Create a Streamlit web app for interactive loan prediction.
- Containerize the project with Docker.
- Add CI/CD for testing and deployment automation.
- Deploy to a cloud platform such as Azure, AWS, or Google Cloud.

##  Screenshots

> Add the following images to an `assets/` or `screenshots/` folder and update the paths below.

| Screenshot | Placeholder |
|---|---|
| Dataset Preview | `assets/screenshots/dataset-preview.png` |
| EDA | `assets/screenshots/eda.png` |
| Correlation Heatmap | `assets/screenshots/correlation-heatmap.png` |
| Confusion Matrix | `assets/screenshots/confusion-matrix.png` |
| Prediction Output | `assets/screenshots/prediction-output.png` |

##  Requirements

```txt
pandas
numpy
matplotlib
seaborn
scikit-learn
jupyter
notebook
ipykernel
```

##  Author

- Name: `Your Name`
- LinkedIn: `https://www.linkedin.com/in/your-profile`
- GitHub: `https://github.com/your-username`
- Email: `your.email@example.com`

##  License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for the full text.

<details>
<summary><strong>MIT License note</strong></summary>

The repository includes a standard MIT License file for open-source use.

</details>
