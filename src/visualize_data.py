import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load prepared dataset
matches = pd.read_csv("data/processed/combined_matches.csv")

# Count match results
result_counts = matches["FTR"].value_counts()

# Create bar chart
plt.figure(figsize=(8, 5))

sns.barplot(
    x=result_counts.index,
    y=result_counts.values
)

plt.title("Distribution of Match Results")
plt.xlabel("Match Result")
plt.ylabel("Number of Matches")
plt.tight_layout()
plt.savefig("reports/charts/match_result_distribution.png", dpi=300)
plt.show()


# Average home and away goals
average_goals = pd.DataFrame({
    "Venue": ["Home", "Away"],
    "Average Goals": [
        matches["FTHG"].mean(),
        matches["FTAG"].mean()
    ]
})

plt.figure(figsize=(8, 5))

sns.barplot(
    data=average_goals,
    x="Venue",
    y="Average Goals"
)

plt.title("Average Goals: Home vs Away")
plt.xlabel("Match Venue")
plt.ylabel("Average Goals")

plt.tight_layout()
plt.savefig("reports/charts/home_vs_away_goals.png", dpi=300)

plt.show()


# Total goals distribution
matches["TotalGoals"] = matches["FTHG"] + matches["FTAG"]

plt.figure(figsize=(9, 5))

sns.countplot(
    data=matches,
    x="TotalGoals"
)

plt.title("Distribution of Total Goals per Match")
plt.xlabel("Total Goals")
plt.ylabel("Number of Matches")
plt.tight_layout()
plt.savefig("reports/charts/total_goals_distribution.png", dpi=300)
plt.show()

# Top 10 goal-scoring teams
home_goals = matches.groupby("HomeTeam")["FTHG"].sum()
away_goals = matches.groupby("AwayTeam")["FTAG"].sum()

total_goals = home_goals.add(away_goals, fill_value=0)

top_teams = total_goals.sort_values(ascending=False).head(10)

plt.figure(figsize=(10, 6))

sns.barplot(
    x=top_teams.values,
    y=top_teams.index
)

plt.title("Top 10 Goal-Scoring Teams")
plt.xlabel("Total Goals Scored")
plt.ylabel("Team")

plt.tight_layout()
plt.savefig("reports/charts/top_goal_scoring_teams.png", dpi=300)
plt.show()

# Home wins vs away wins by team
home_wins = matches[matches["FTR"] == "H"]["HomeTeam"].value_counts()
away_wins = matches[matches["FTR"] == "A"]["AwayTeam"].value_counts()

win_comparison = pd.DataFrame({
    "Home Wins": home_wins,
    "Away Wins": away_wins
}).fillna(0)

top_teams = win_comparison.sum(axis=1).sort_values(ascending=False).head(10).index

win_comparison = win_comparison.loc[top_teams]

win_comparison.plot(
    kind="bar",
    figsize=(12, 6)
)

plt.title("Home Wins vs Away Wins — Top 10 Teams")
plt.xlabel("Team")
plt.ylabel("Number of Wins")
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.savefig("reports/charts/home_vs_away_wins.png", dpi=300)
plt.show()