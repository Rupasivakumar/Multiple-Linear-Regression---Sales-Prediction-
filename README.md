# Multiple Linear Regression - Sales Prediction

A machine learning project that implements **Multiple Linear Regression** using Python and [Scikit-Learn](https://scikit-learn.org/) to predict retail **Sales** from order **Quantity** and **Discount** using the Superstore dataset.

---

## Project Overview

This project demonstrates how to predict a continuous target variable (**Sales**) from multiple input features using supervised machine learning in [Google Colab](https://colab.research.google.com/) / Jupyter Notebook.

- **Notebook:** `Multiple Linear Regression - Sales Prediction.ipynb`
- **Dataset:** `Sample - Superstore.csv` (9,994 rows, 21 columns, 0 missing values)
- **Algorithm:** Multiple Linear Regression (`LinearRegression`)
- **Author:** Nandhini

---

## Technologies & Libraries Used

- **Python 3**
- **[Pandas](https://pandas.pydata.org/)** – Data loading, inspection, DataFrame handling, and train/test prediction comparison
- **[NumPy](https://numpy.org/)** – Numerical operations (including `RMSE` calculation via `np.sqrt`)
- **[Scikit-Learn](https://scikit-learn.org/)** – `train_test_split`, `LinearRegression`, and regression evaluation metrics (`MAE`, `MSE`, `R²`)
- **Google Colab / Jupyter Notebook** – Interactive execution environment

---

## Feature Selection

- **Independent Variables (`X`):** `Quantity`, `Discount`
- **Dependent Variable (`Y`):** `Sales`

---

## Regression Equation & Model Training

The model fits a linear relationship of the form:

$$\text{Sales} = b_0 + b_1(\text{Quantity}) + b_2(\text{Discount})$$

- **Train / Test Split:** 80% training (`7,995` samples) and 20% testing (`1,999` samples) with `random_state=42`
- **Learned Equation:**
  $$\text{Sales} = 46.95 + (52.74 \times \text{Quantity}) + (-128.73 \times \text{Discount})$$
  - **Intercept (`b0`):** `46.9480`
  - **Coefficient for `Quantity` (`b1`):** `52.7402`
  - **Coefficient for `Discount` (`b2`):** `-128.7345`

---

## Project Workflow

1. **Install & Import Libraries** – Set up `pandas`, `numpy`, and `scikit-learn` modules.
2. **Load & Inspect Dataset** – Read `Sample - Superstore.csv` (`encoding='latin-1'`) and inspect rows, data types (`df.info()`), shape (`(9994, 21)`), summary stats (`df.describe()`), and missing values (`df.isnull().sum()`).
3. **Select Features & Target** – Assign `Quantity` and `Discount` to `X` and `Sales` to `y`.
4. **Train-Test Split** – Split data into an 80/20 train-test split (`random_state=42`).
5. **Train Model** – Fit `LinearRegression()` on `(x_train, y_train)`.
6. **Predict & Evaluate** – Generate test predictions (`y_pred`) and evaluate performance using **MAE**, **MSE**, **RMSE**, and **R² Score**.

---

## Model Evaluation Results

| Metric | Value |
| :--- | :--- |
| **Mean Absolute Error (MAE)** | `274.9842` |
| **Mean Squared Error (MSE)** | `569,282.5683` |
| **Root Mean Squared Error (RMSE)** | `754.5082` |
| **R² Score** | `0.0363` |

---

## Conclusion & Next Steps

This project covers the end-to-end workflow of building and evaluating a Multiple Linear Regression baseline in Python. Because `Quantity` and `Discount` alone account for ~3.63% of the variance in `Sales` ($R^2 \approx 0.0363$), adding categorical and financial attributes (such as `Category`, `Sub-Category`, `Segment`, and `Profit`) with encoding or trying non-linear regressors is a strong next step to improve predictive accuracy.
