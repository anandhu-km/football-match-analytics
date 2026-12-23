
import pandas as pd
import glob
import os

# Find all CSV files
files = glob.glob("data/raw/*.csv")

# Store all seasons
all_matches = []

for file in files:
    df = pd.read_csv(file)

    # Keep only the columns needed for our project
    df = df[[
        "Date",
        "HomeTeam",
        "AwayTeam",
        "FTHG",
        "FTAG",
        "FTR"
    ]]

    all_matches.append(df)

# Combine all seasons
matches = pd.concat(all_matches, ignore_index=True)

# Remove rows with missing essential values
matches = matches.dropna()

# Convert date into datetime format
matches["Date"] = pd.to_datetime(
    matches["Date"],
    dayfirst=True,
    errors="coerce"
)

# Remove invalid dates
matches = matches.dropna(subset=["Date"])

# Sort matches by date
matches = matches.sort_values("Date")

# Save the combined dataset
matches.to_csv(
    "data/processed/combined_matches.csv",
    index=False
)

print("Data preparation completed!")
print("Total matches:", len(matches))
print("\nFirst 5 rows:")
print(matches.head())
print("\nDataset information:")
print(matches.info())


print("\nMatch Result Distribution:")
print(matches["FTR"].value_counts())

print("\nMatch Result Percentages:")
print(matches["FTR"].value_counts(normalize=True) * 100)

print("\nTop 10 Home Teams:")
print(matches["HomeTeam"].value_counts().head(10))

print("\nTop 10 Away Teams:")
print(matches["AwayTeam"].value_counts().head(10))

print("\nTotal Unique Teams:")
print(pd.concat([
    matches["HomeTeam"],
    matches["AwayTeam"]
]).nunique())


print("\n--- Goals Analysis ---")

matches["TotalGoals"] = matches["FTHG"] + matches["FTAG"]

print("Average Home Goals:", matches["FTHG"].mean())
print("Average Away Goals:", matches["FTAG"].mean())
print("Average Total Goals:", matches["TotalGoals"].mean())

print("Total Goals in Dataset:", matches["TotalGoals"].sum())

print("\nHighest Scoring Match:")
print(
    matches.loc[
        matches["TotalGoals"].idxmax(),
        ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "TotalGoals"]
    ]
)


print("\n--- Home Advantage Analysis ---")

home_wins = (matches["FTR"] == "H").sum()
away_wins = (matches["FTR"] == "A").sum()
draws = (matches["FTR"] == "D").sum()

total = len(matches)

print("Home Win Rate:", round(home_wins / total * 100, 2), "%")
print("Away Win Rate:", round(away_wins / total * 100, 2), "%")
print("Draw Rate:", round(draws / total * 100, 2), "%")

print(
    "Home Advantage:",
    round((home_wins - away_wins) / total * 100, 2),
    "percentage points"
)



print("\n--- Goals by Match Result ---")

result_analysis = matches.groupby("FTR").agg(
    Matches=("FTR", "count"),
    Average_Home_Goals=("FTHG", "mean"),
    Average_Away_Goals=("FTAG", "mean")
)

print(result_analysis.round(2))


print("\n--- Top 10 Goal Scoring Teams ---")

home_goals = matches.groupby("HomeTeam")["FTHG"].sum()
away_goals = matches.groupby("AwayTeam")["FTAG"].sum()

total_team_goals = home_goals.add(
    away_goals,
    fill_value=0
)

top_scorers = total_team_goals.sort_values(
    ascending=False
).head(10)

print(top_scorers)


print("\n--- Top 10 Teams Conceding Goals ---")

home_conceded = matches.groupby("HomeTeam")["FTAG"].sum()
away_conceded = matches.groupby("AwayTeam")["FTHG"].sum()

total_conceded = home_conceded.add(
    away_conceded,
    fill_value=0
)

top_conceding = total_conceded.sort_values(
    ascending=False
).head(10)

print(top_conceding)

print("\n--- Average Goals Scored by Teams ---")

home_avg = matches.groupby("HomeTeam")["FTHG"].mean()
away_avg = matches.groupby("AwayTeam")["FTAG"].mean()

total_goals = matches.groupby("HomeTeam")["FTHG"].sum().add(
    matches.groupby("AwayTeam")["FTAG"].sum(),
    fill_value=0
)

total_matches = matches["HomeTeam"].value_counts().add(
    matches["AwayTeam"].value_counts(),
    fill_value=0
)

average_goals = (total_goals / total_matches).sort_values(
    ascending=False
)

print(average_goals.head(10).round(2))

print("\n--- Average Goals Conceded by Teams ---")

home_conceded = matches.groupby("HomeTeam")["FTAG"].sum()
away_conceded = matches.groupby("AwayTeam")["FTHG"].sum()

total_conceded = home_conceded.add(
    away_conceded,
    fill_value=0
)

total_matches = matches["HomeTeam"].value_counts().add(
    matches["AwayTeam"].value_counts(),
    fill_value=0
)

average_conceded = (
    total_conceded / total_matches
).sort_values(ascending=False)

print(average_conceded.head(10).round(2))


print("\n--- Home vs Away Wins ---")

home_wins = matches[matches["FTR"] == "H"].groupby(
    "HomeTeam"
).size()

away_wins = matches[matches["FTR"] == "A"].groupby(
    "AwayTeam"
).size()

print("\nTop 10 Home Winning Teams:")
print(home_wins.sort_values(ascending=False).head(10))

print("\nTop 10 Away Winning Teams:")
print(away_wins.sort_values(ascending=False).head(10))


print("\n--- Top 10 Teams with Most Draws ---")

home_draws = matches[matches["FTR"] == "D"].groupby(
    "HomeTeam"
).size()

away_draws = matches[matches["FTR"] == "D"].groupby(
    "AwayTeam"
).size()

total_draws = home_draws.add(
    away_draws,
    fill_value=0
)

print(total_draws.sort_values(ascending=False).head(10))

print("\n--- Total Goals Distribution ---")

matches["TotalGoals"] = matches["FTHG"] + matches["FTAG"]

goal_distribution = matches["TotalGoals"].value_counts().sort_index()

print(goal_distribution)

print("\n--- Match Result Distribution by Year ---")

matches["Year"] = matches["Date"].dt.year

year_analysis = matches.groupby(
    "Year"
)["FTR"].value_counts().unstack(fill_value=0)

print(year_analysis)


print("\n--- Home vs Away Average Goals ---")

home_avg_goals = matches["FTHG"].mean()
away_avg_goals = matches["FTAG"].mean()

print("Average Home Goals:", round(home_avg_goals, 2))
print("Average Away Goals:", round(away_avg_goals, 2))

print(
    "Difference:",
    round(home_avg_goals - away_avg_goals, 2)
)

print("\n--- Final Data Quality Check ---")

print("Total rows:", len(matches))

print("Duplicate rows:", matches.duplicated().sum())

print("Missing values:")
print(matches.isnull().sum())

print("Date range:")
print("Start:", matches["Date"].min())
print("End:", matches["Date"].max())

print("Unique home teams:", matches["HomeTeam"].nunique())
print("Unique away teams:", matches["AwayTeam"].nunique())

print("Invalid match results:")
print(matches[~matches["FTR"].isin(["H", "D", "A"])].shape[0])