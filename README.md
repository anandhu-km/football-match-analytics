# ⚽ Football Match Analytics & Prediction System

## Project Overview

This project analyzes historical English Premier League (EPL) football matches and uses Machine Learning to predict match outcomes.

The system predicts three possible results:
- Home Win
- Draw
- Away Win

It includes data cleaning, Exploratory Data Analysis (EDA), feature engineering, Machine Learning model training, evaluation, and an interactive Streamlit dashboard.

## Project Objectives

- Analyze historical EPL match results and goal-scoring patterns.
- Explore home advantage and team performance.
- Calculate teams' recent form using previous match results.
- Train and compare Machine Learning classification models.
- Build an interactive dashboard for match outcome predictions.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib

## Dataset

Source: [Football-Data UK](https://www.football-data.co.uk/englandm.php)

- 3,960 historical matches
- 34 unique teams
- Date range: August 2015 – December 2026

## Exploratory Data Analysis

The project includes 15 analyses covering:
- Match result distribution
- Home and away performance
- Average goals
- Top goal-scoring teams
- Teams conceding the most goals
- Team wins and draws
- Total goals distribution
- Year-wise match result trends
- Data quality checks

### Visualizations

![Match Result Distribution](reports/charts/match_result_distribution.png)

![Home vs Away Goals](reports/charts/home_vs_away_goals.png)

![Total Goals Distribution](reports/charts/total_goals_distribution.png)

![Top Goal Scoring Teams](reports/charts/top_goal_scoring_teams.png)

![Home vs Away Wins](reports/charts/home_vs_away_wins.png)



## Machine Learning Models

Two classification algorithms were trained:

1. Logistic Regression
2. Random Forest Classifier

### Feature Engineering

The models use:
- Home and away team identity
- Average goals scored in the previous five matches
- Average goals conceded in the previous five matches
- Average points earned in the previous five matches

Historical form features use only earlier match dates to avoid future information leakage.

### Model Evaluation

| Model | Accuracy |
|---|---:|
| Logistic Regression | 45.21% |
| Random Forest | 43.45% |

The models were evaluated using a chronological train-test split to simulate predicting future matches from historical data.

Accuracy is modest, so these results should be treated as an experimental baseline rather than reliable match forecasts.

## Interactive Dashboard

The Streamlit dashboard allows users to:
- Select home and away teams.
- Choose a Machine Learning model.
- Predict match outcomes.
- View probabilities for all three outcomes.
- Compare historical team statistics.

### Dashboard Screenshots

**1. Dashboard Home Page**

![Dashboard Home](screenshots/dashboard_home.png)

**2. Match Prediction Result**

![Match Prediction](screenshots/prediction.png)

## Project Structure

```text
football-match-analytics/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── dashboard/
│   └── app.py
│
├── models/
│   ├── logistic_regression.pkl
│   └── random_forest.pkl
│
├── reports/
│   ├── charts/
│   └── model_comparison.csv
│
├── src/
│   ├── prepare_data.py
│   ├── visualize_data.py
│   ├── feature_engineering.py
│   └── train_model.py
│
├── requirements.txt
└── README.md
```

## How to Run the Project

### 1. Clone the repository

```bash
git clone https://github.com/anandhu-km/football-match-analytics.git
cd football-match-analytics
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows:

```powershell
.\venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the dashboard

```bash
streamlit run dashboard/app.py
```

## Future Improvements

- Add more advanced team performance features.
- Experiment with additional classification algorithms.
- Improve prediction performance.
- Add interactive historical performance visualizations.
- Improve the dashboard with additional analytics.

## Author

Developed as an individual Machine Learning and Data Analytics portfolio project.