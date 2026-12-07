# Flight Price Prediction

Predicting the ticket price of Indian domestic flights from the airline, route, travel class, stops, duration and how many days are left before departure.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikit-learn&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-2E7D32)

[Notebook Walkthrough](https://img.shields.io/badge/LightGBM-2E7D32](https://drive.google.com/file/d/1MAwI8AJjD_vwW4GB15wT6UIyu0niLLxn/view?usp=drive_link))

This is a regression problem from a Kaggle competition, scored with **R²**. I started from a Linear Regression baseline, compared nine models, and reached an **R² of 0.974** (5-fold cross-validation) with a feature-engineered LightGBM model.

[Notebook](notebook.ipynb) · [Kaggle competition](https://www.kaggle.com/competitions/mlp-sept-2026-ka-1)

---

## Results

| Model | R² | RMSE (₹) | Evaluation |
|---|---|---|---|
| **LightGBM, feature engineered** | **0.9740** | **3,662** | 5-fold CV |
| Random Forest, tuned | 0.9662 | 4,218 | 80/20 split |
| HistGradientBoosting | 0.9642 | 4,345 | 80/20 split |
| Gradient Boosting | 0.9632 | 4,403 | 80/20 split |
| Random Forest | 0.9624 | 4,451 | 80/20 split |
| Extra Trees | 0.9614 | 4,509 | 80/20 split |
| Decision Tree | 0.9519 | 5,035 | 80/20 split |
| AdaBoost | 0.9498 | 5,141 | 80/20 split |
| Ridge Regression | 0.9083 | 6,950 | 80/20 split |
| Linear Regression (baseline) | 0.9083 | 6,950 | 80/20 split |

The LightGBM score is cross-validated on the full training data, while the other models use a single 80/20 split, so the comparison is indicative rather than strictly like-for-like.

![Model comparison](images/model-comparison.png)

## What the data says

- **Travel class is the biggest driver of price.** Business class tickets cost far more than Economy.
- **Prices jump in the last 1 to 3 days before departure.**
- **Vistara and Air India have the highest average prices**, mostly because they sell Business class seats.

![Exploratory analysis](images/eda.png)

## Approach

**1. Data cleaning**
- Filled missing categorical values (`departure`, `stops`) with the mode and numeric values (`duration`, `days_left`) with the median, using training-set statistics for both train and test.
- Dropped duplicate rows based on all feature columns.
- Kept the price and duration outliers on purpose. They are real Business class tickets and long multi-stop flights, and removing them would hurt predictions on expensive tickets.

**2. Preprocessing for the scikit-learn models**
- Standardized numeric features and one-hot encoded categorical ones with a `ColumnTransformer`.
- 80/20 train/validation split with a fixed random seed.

**3. Feature engineering for the final model**

| Feature | Idea |
|---|---|
| `route` | source and destination together |
| `dep_arr` | departure and arrival time slot together |
| `class_route` | travel class combined with the route |
| `stops_num` | stops as a number (0, 1, 2) |
| `urgency` | `1 / (days_left + 1)`, which grows as the departure date gets close |
| `airline` (recovered) | missing airline names filled in from the flight code prefix (AI, UK, G8, ...) |

**4. Final model**
- LightGBM with native categorical features, 5-fold cross-validation and early stopping.
- Test predictions are averaged across the 5 folds.

## Project structure

```
flight-price-prediction/
├── notebook.ipynb
├── requirements.txt
├── README.md
└── images/
    ├── eda.png
    └── model-comparison.png
```

## Run it yourself

```bash
git clone https://github.com/<your-username>/flight-price-prediction.git
cd flight-price-prediction
pip install -r requirements.txt
```

1. Download the data from the [Kaggle competition page](https://www.kaggle.com/competitions/mlp-sept-2026-ka-1) (it is not included in this repository).
2. In the first code cells of `notebook.ipynb`, set `DATA_DIR` to the folder that holds `train.csv`, `test.csv` and `sample_submission.csv`.
3. Run all cells.

## Tech stack

Python, pandas, NumPy, scikit-learn, LightGBM, Matplotlib

## Author

**Tushar** · [GitHub](https://github.com/<your-username>) · [LinkedIn](https://www.linkedin.com/in/<your-handle>)
