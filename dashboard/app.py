import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="Football Match Predictor",
    page_icon="⚽",
    layout="wide"
)

# Load trained models
logistic_model = joblib.load("models/logistic_regression.pkl")
random_forest_model = joblib.load("models/random_forest.pkl")

# Load historical dataset
data = pd.read_csv("data/processed/model_dataset.csv")

# Load original historical match results
history = pd.read_csv("data/processed/combined_matches.csv")

history["Date"] = pd.to_datetime(history["Date"])
history = history.sort_values("Date").reset_index(drop=True)

# Get available teams
teams = sorted(
    set(data["HomeTeam"].unique()) |
    set(data["AwayTeam"].unique())
)

st.title("⚽ Football Match Analytics & Prediction")

st.markdown("""
### English Premier League Match Predictor

This application uses historical football match data and
Machine Learning to predict three possible match outcomes:

- Home Win
- Draw
- Away Win

Select two teams and a Machine Learning model to generate
a prediction based on their recent performance.
""")

st.sidebar.title("About This Project")

st.sidebar.write("""
**Models Used**
- Logistic Regression
- Random Forest

**Features**
- Recent goals scored
- Recent goals conceded
- Recent points
- Home and away team information

**Dataset:** Historical English Premier League matches.
""")


print("Dashboard setup completed!")


# Team selection
st.subheader("Select Match Teams")

col1, col2 = st.columns(2)

with col1:
    home_team = st.selectbox(
        "Select Home Team",
        teams
    )

with col2:
    away_team = st.selectbox(
        "Select Away Team",
        [team for team in teams if team != home_team]
    )

# Model selection
selected_model = st.selectbox(
    "Choose Prediction Model",
    ["Logistic Regression", "Random Forest"]
)


# Calculate a team's latest 5-match form
def get_team_form(team):

    home_matches = history[history["HomeTeam"] == team].copy()

    away_matches = history[history["AwayTeam"] == team].copy()

    home_matches["GoalsScored"] = home_matches["FTHG"]
    home_matches["GoalsConceded"] = home_matches["FTAG"]

    away_matches["GoalsScored"] = away_matches["FTAG"]
    away_matches["GoalsConceded"] = away_matches["FTHG"]

    home_matches["Points"] = home_matches["FTR"].map({
        "H": 3, "D": 1, "A": 0
    })

    away_matches["Points"] = away_matches["FTR"].map({
        "H": 0, "D": 1, "A": 3
    })

    team_matches = pd.concat(
        [home_matches, away_matches],
        ignore_index=True
    )

    team_matches = team_matches.sort_values("Date")

    recent = team_matches.tail(5)

    return {
        "AvgGoalsScored": recent["GoalsScored"].mean(),
        "AvgGoalsConceded": recent["GoalsConceded"].mean(),
        "AvgPoints": recent["Points"].mean()
    }



# Prepare input features for prediction
def prepare_prediction_input(home_team, away_team):

    home_form = get_team_form(home_team)
    away_form = get_team_form(away_team)

    input_data = pd.DataFrame([{
        "HomeTeam": home_team,
        "AwayTeam": away_team,
        "Home_AvgGoalsScored": home_form["AvgGoalsScored"],
        "Home_AvgGoalsConceded": home_form["AvgGoalsConceded"],
        "Home_AvgPoints": home_form["AvgPoints"],
        "Away_AvgGoalsScored": away_form["AvgGoalsScored"],
        "Away_AvgGoalsConceded": away_form["AvgGoalsConceded"],
        "Away_AvgPoints": away_form["AvgPoints"]
    }])

    return input_data


# Prediction button
if st.button("Predict Match Result", type="primary"):

    if home_team == away_team:
        st.error("Please select two different teams.")

    else:
        # Prepare input data
        input_data = prepare_prediction_input(
            home_team,
            away_team
        )

        # Select model
        if selected_model == "Logistic Regression":
            model = logistic_model
        else:
            model = random_forest_model

        # Make prediction
        prediction = model.predict(input_data)[0]

        probabilities = model.predict_proba(input_data)[0]

        result_mapping = {
            0: "Home Win",
            1: "Draw",
            2: "Away Win"
        }

        st.subheader("Prediction Result")

        # Display predicted outcome
        if prediction == 0:
            st.success(f"🏠 Predicted Result: {result_mapping[prediction]}")
        elif prediction == 1:
            st.warning(f"🤝 Predicted Result: {result_mapping[prediction]}")
        else:
            st.info(f"✈️ Predicted Result: {result_mapping[prediction]}")

        st.subheader("Prediction Probabilities")

        probability_df = pd.DataFrame({
           "Match Outcome": ["Home Win", "Draw", "Away Win"],
           "Probability": probabilities * 100
        })

        probability_df["Probability"] = probability_df["Probability"].round(2)

        st.bar_chart(
           probability_df.set_index("Match Outcome")
        )

        st.dataframe(
            probability_df,
            hide_index=True,
            use_container_width=True 
        )


# Historical Team Statistics
st.subheader("Historical Team Statistics")

def get_team_statistics(team):

    home_matches = history[history["HomeTeam"] == team]

    away_matches = history[history["AwayTeam"] == team]

    total_matches = len(home_matches) + len(away_matches)

    wins = (
        len(home_matches[home_matches["FTR"] == "H"]) +
        len(away_matches[away_matches["FTR"] == "A"])
    )

    draws = len(history[
        (
            (history["HomeTeam"] == team) |
            (history["AwayTeam"] == team)
        ) &
        (history["FTR"] == "D")
    ])

    losses = total_matches - wins - draws

    return total_matches, wins, draws, losses


home_stats = get_team_statistics(home_team)
away_stats = get_team_statistics(away_team)

col1, col2 = st.columns(2)

with col1:
    st.write(f"### {home_team}")
    st.metric("Matches Played", home_stats[0])
    st.metric("Wins", home_stats[1])
    st.metric("Draws", home_stats[2])
    st.metric("Losses", home_stats[3])

with col2:
    st.write(f"### {away_team}")
    st.metric("Matches Played", away_stats[0])
    st.metric("Wins", away_stats[1])
    st.metric("Draws", away_stats[2])
    st.metric("Losses", away_stats[3])