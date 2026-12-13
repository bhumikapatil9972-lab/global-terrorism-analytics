# Global Terrorism Analytics

A Streamlit dashboard that explores the Global Terrorism Database (GTD).

## Features
- Interactive filters
- Map view
- Breakdowns and charts
- Machine learning analysis
- Data table view

## Tech Stack
Python, Streamlit, Pandas, NumPy, Plotly, Scikit-learn.

## Machine Learning
Classifies the attack type using Country, Region, Target, Weapon, Year and Month.
Models compared:
- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting

| Model               | Accuracy | Weighted F1 |
|---|---|---|
| Baseline            | 50.60%   | -     |
| Logistic Regression | 75.64%   | 0.771 |
| Decision Tree       | 77.63%   | 0.786 |
| Random Forest       | 79.76%   | 0.805 |
| Gradient Boosting   | 78.82%   | 0.798 |


## How to Run
1. pip install -r requirements.txt.
2. Download the GTD dataset and place it where the code expects it
3. Run `python -m streamlit run dashboard_v2.py`
