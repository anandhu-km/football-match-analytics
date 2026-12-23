import pandas as pd

# Load dataset
matches = pd.read_csv("data/processed/combined_matches.csv")

# Convert Date column
matches["Date"] = pd.to_datetime(matches["Date"])

# Sort matches by date
matches = matches.sort_values("Date").reset_index(drop=True)

print("Dataset loaded successfully!")
print(matches.head())
print("\nDataset shape:", matches.shape)


# Convert match result into numerical values
result_mapping = {
    "H": 0,
    "D": 1,
    "A": 2
}

matches["Target"] = matches["FTR"].map(result_mapping)

print("\nTarget variable created!")
print(matches[["HomeTeam", "AwayTeam", "FTR", "Target"]].head(10))

print("\nTarget distribution:")
print(matches["Target"].value_counts().sort_index())


# Create team-level match history

matches["MatchID"] = matches.index

home_history = pd.DataFrame({
    "MatchID": matches["MatchID"],
    "Date": matches["Date"],
    "Team": matches["HomeTeam"],
    "GoalsScored": matches["FTHG"],
    "GoalsConceded": matches["FTAG"],
    "Points": matches["Target"].map({
        0: 3,
        1: 1,
        2: 0
    })
})

away_history = pd.DataFrame({
    "MatchID": matches["MatchID"],
    "Date": matches["Date"],
    "Team": matches["AwayTeam"],
    "GoalsScored": matches["FTAG"],
    "GoalsConceded": matches["FTHG"],
    "Points": matches["Target"].map({
        0: 0,
        1: 1,
        2: 3
    })
})

team_history = pd.concat(
    [home_history, away_history],
    ignore_index=True
)

team_history = team_history.sort_values(
    ["Team", "Date"]
).reset_index(drop=True)

print("\nTeam history created!")
print(team_history.head(10))
print("\nTeam history shape:", team_history.shape)




# Calculate form using only matches from earlier dates

team_daily = (
    team_history.groupby(["Team", "Date"], as_index=False)
    [["GoalsScored", "GoalsConceded", "Points"]]
    .mean()
)

team_daily = team_daily.sort_values(
    ["Team", "Date"]
).reset_index(drop=True)

form_columns = ["GoalsScored", "GoalsConceded", "Points"]

for column in form_columns:
    team_daily[f"Avg{column}_Last5"] = (
        team_daily.groupby("Team")[column]
        .transform(lambda x: x.shift(1).rolling(5, min_periods=1).mean())
    )

# Fill missing values
new_form_columns = [
    "AvgGoalsScored_Last5",
    "AvgGoalsConceded_Last5",
    "AvgPoints_Last5"
]

team_daily[new_form_columns] = team_daily[new_form_columns].fillna(0)

# Attach historical form to every match on that date
team_history = team_history.merge(
    team_daily[["Team", "Date"] + new_form_columns],
    on=["Team", "Date"],
    how="left"
)

print("\nSame-date leakage prevention applied!")
print(team_history.head())

team_history[form_columns] = team_history[form_columns].fillna(0)

print("\nPrevious 5-match form calculated!")
print(team_history.head(10))


# Connect team history with match details
history_with_matches = team_history.merge(
    matches[["MatchID", "HomeTeam", "AwayTeam"]],
    on="MatchID"
)

# Extract home team form
home_form = history_with_matches[
    history_with_matches["Team"] == history_with_matches["HomeTeam"]
].copy()

# Extract away team form
away_form = history_with_matches[
    history_with_matches["Team"] == history_with_matches["AwayTeam"]
].copy()

# Keep only required columns
form_columns = [
    "MatchID",
    "AvgGoalsScored_Last5",
    "AvgGoalsConceded_Last5",
    "AvgPoints_Last5"
]

home_form = home_form[form_columns].copy()
away_form = away_form[form_columns].copy()

# Rename columns to identify home and away features
home_form.columns = [
    "MatchID",
    "Home_AvgGoalsScored",
    "Home_AvgGoalsConceded",
    "Home_AvgPoints"
]

away_form.columns = [
    "MatchID",
    "Away_AvgGoalsScored",
    "Away_AvgGoalsConceded",
    "Away_AvgPoints"
]

print("\nHome form shape:", home_form.shape)
print("Away form shape:", away_form.shape)

print("\nHome form sample:")
print(home_form.head())

# Combine home and away form
matches = matches.merge(
    home_form,
    on="MatchID",
    how="left"
)

matches = matches.merge(
    away_form,
    on="MatchID",
    how="left"
)

print("\nHome and away form combined!")
print(matches.head())

print("\nFinal dataset shape:", matches.shape)

print("\nMissing values:")
print(matches.isnull().sum())

# Select features for machine learning

feature_columns = [
    "HomeTeam",
    "AwayTeam",
    "Home_AvgGoalsScored",
    "Home_AvgGoalsConceded",
    "Home_AvgPoints",
    "Away_AvgGoalsScored",
    "Away_AvgGoalsConceded",
    "Away_AvgPoints"
]

X = matches[feature_columns]
y = matches["Target"]

print("\nFeatures selected!")
print("\nFeature columns:")
print(X.columns.tolist())

print("\nFeature dataset shape:", X.shape)
print("Target dataset shape:", y.shape)

print("\nSample features:")
print(X.head())


# Save engineered dataset

model_data = matches[
    ["Date"] + feature_columns + ["Target"]
]

model_data.to_csv(
    "data/processed/model_dataset.csv",
    index=False
)

print("\nEngineered dataset saved successfully!")
print("File: data/processed/model_dataset.csv")
print("Dataset shape:", model_data.shape)