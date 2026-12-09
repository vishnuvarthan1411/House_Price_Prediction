# House Price Prediction (HomeVista Properties)

A supervised machine learning project that predicts the sale price of a house from its physical features, location and condition. The main model is **Linear Regression**, compared against Decision Tree, Random Forest and Gradient Boosting.

## Problem

HomeVista Properties sells thousands of houses every year and wants to automate pricing. The task is a **regression** problem: predict `SalePrice` (a continuous number) from historical property data.

## Dataset

- 2,919 rows and 13 columns in the file. **1,459 rows have no `SalePrice`**, so they cannot be used for training or scoring. After removing them, **1,460 labeled houses** remain.
- `Id` is dropped because it is only a row number.

| Type | Columns |
|---|---|
| Numeric | LotArea, OverallCond, YearBuilt, YearRemodAdd, BsmtFinSF2, TotalBsmtSF |
| Categorical | MSSubClass (a code, treated as a category), MSZoning, LotConfig, BldgType, Exterior1st |
| Target | SalePrice |

## Approach

1. **Load and explore (EDA):** price distribution, correlation heatmap, scatter plots, box plots.
2. **Clean:** keep only rows with a known price; fill the few missing values inside the pipeline (median for numbers, most frequent for categories).
3. **Feature engineering:** two derived features, `HouseAge` and `YearsSinceRemodel` (reference year 2010); one-hot encoding with `drop="first"` to avoid the dummy variable trap; standard scaling of numeric features.
4. **Split:** 80% train, 20% test (`random_state=42`).
5. **Pipeline:** a scikit-learn `ColumnTransformer` + `Pipeline`, so all preprocessing is fitted on the training data only (no data leakage).
6. **Evaluate:** R², MAE, RMSE, MAPE, 5-fold cross-validation, residual plot.
7. **Compare and tune:** four models, then `GridSearchCV` on Random Forest.

## Results

### Main model: Linear Regression

| Set | MAE | RMSE | R² |
|---|---|---|---|
| Train | 28,667 | 45,354 | 0.655 |
| Test | 32,038 | 50,708 | 0.665 |

- 5-fold cross-validation mean R² = 0.62.
- Mean absolute percentage error (MAPE) = 18.4%. About 67% of test houses are predicted within 20% of their true price.
- Train and test scores are close, so the model is not overfitting. It is mildly **underfitting**: a straight-line model with 11 columns cannot capture everything.

### Model comparison

| Model | Train R² | Test R² | CV R² | MAE | MAPE |
|---|---|---|---|---|---|
| Linear Regression | 0.655 | 0.665 | 0.620 | 32,038 | 18.4% |
| Decision Tree | 1.000 | 0.684 | 0.588 | 31,129 | 19.2% |
| Random Forest | 0.969 | 0.834 | 0.768 | 22,313 | 13.6% |
| Gradient Boosting | 0.913 | 0.835 | 0.755 | 23,135 | 14.4% |
| Random Forest (tuned) | 0.969 | 0.830 | 0.769 | 22,418 | 13.7% |

- Random Forest and Gradient Boosting improve test R² from 0.665 to about 0.83.
- The Decision Tree overfits (train R² = 1.0, CV R² = 0.588).
- Tuning Random Forest (best: `max_depth=20`, `min_samples_leaf=1`, `n_estimators=300`) gave almost no gain, so the limit comes from the available features, not the settings.

### Most important features (tuned Random Forest)

| Feature | Importance |
|---|---|
| TotalBsmtSF | 0.331 |
| YearBuilt | 0.158 |
| HouseAge | 0.148 |
| LotArea | 0.132 |
| MSSubClass = 60 (2-story) | 0.077 |

`YearBuilt` and `HouseAge` carry the same information, so their importance is shared between them.

## Limitations

- Only 11 features. Strong price drivers such as overall quality and living area are not in this dataset.
- A straight-line model cannot capture curved or interacting effects.
- A few outliers in `LotArea` and `TotalBsmtSF` were kept.
- Price is right-skewed, and expensive houses tend to be under-predicted.
- Some categories (for example `Exterior1st_Stone`) have very few houses, so their coefficients are unreliable.

## Next steps

- Log-transform the target price.
- Try Ridge and Lasso regression.
- Add richer features if more data columns are available.
- Build a small Streamlit app for live predictions.

## How to run

```bash
pip install jupyterlab pandas numpy matplotlib seaborn scikit-learn joblib
jupyter lab
```

Open `house_price.ipynb`, make sure `HousePricePrediction.csv` is in the same folder, and run **Kernel → Restart Kernel and Run All Cells**.

## Project structure

```
house-price-prediction/
├── HousePricePrediction.csv
├── house_price.ipynb
├── house_model.pkl
├── requirements.txt
└── README.md
```

## Tools

Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn, joblib, JupyterLab.