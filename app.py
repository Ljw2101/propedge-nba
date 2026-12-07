
import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="PropEdge NBA",
    page_icon="🏀",
    layout="wide"
)

st.title("🏀 PropEdge NBA")
st.caption("NBA Player Prop Prediction Dashboard")

DATA_URL = "https://github.com/WalrusQuant/sportsleader-data/releases/download/nba_player_game_logs/2027.parquet"

@st.cache_data(ttl=3600)
def load_data():
    return pd.read_parquet(DATA_URL)

try:
    df = load_data()
except Exception as e:
    st.error("Couldn't load the NBA dataset.")
    st.write("Error:", str(e))
    st.stop()

required = ["player_name", "game_date", "points", "rebounds", "assists"]
missing = [c for c in required if c not in df.columns]

if missing:
    st.error(f"Dataset is missing these columns: {missing}")
    st.write("Available columns:", df.columns.tolist())
    st.stop()

df["game_date"] = pd.to_datetime(df["game_date"])
df = df.sort_values(["player_name", "game_date"])

markets = ["points", "rebounds", "assists"]

for market in markets:
    df[f"{market}_prediction"] = (
        df.groupby("player_name")[market]
        .transform(lambda x: x.shift(1).rolling(5).mean())
    )
    df[f"{market}_error"] = (
        df[market] - df[f"{market}_prediction"]
    ).abs()

latest = df.groupby("player_name").tail(1).copy()

errors = df.groupby("player_name").agg(
    points_error=("points_error", "mean"),
    rebounds_error=("rebounds_error", "mean"),
    assists_error=("assists_error", "mean")
).reset_index()

results = latest.drop(
    columns=["points_error", "rebounds_error", "assists_error"],
    errors="ignore"
).merge(errors, on="player_name")

st.metric("Players in dataset", df["player_name"].nunique())

st.divider()

player = st.selectbox(
    "Search for a player",
    sorted(df["player_name"].dropna().unique())
)

player_data = results[results["player_name"] == player].iloc[0]

st.subheader(player)

col1, col2, col3 = st.columns(3)

col1.metric(
    "Points prediction",
    f"{player_data['points_prediction']:.1f}"
    if pd.notna(player_data["points_prediction"]) else "Not enough data"
)

col2.metric(
    "Rebounds prediction",
    f"{player_data['rebounds_prediction']:.1f}"
    if pd.notna(player_data["rebounds_prediction"]) else "Not enough data"
)

col3.metric(
    "Assists prediction",
    f"{player_data['assists_prediction']:.1f}"
    if pd.notna(player_data["assists_prediction"]) else "Not enough data"
)

st.subheader("Historical prediction error")

st.write(
    "Lower numbers mean the five-game baseline was closer to the actual result."
)

error_data = pd.DataFrame({
    "Market": ["Points", "Rebounds", "Assists"],
    "Average error": [
        player_data["points_error"],
        player_data["rebounds_error"],
        player_data["assists_error"]
    ]
})

st.dataframe(error_data, use_container_width=True)

st.subheader("Player rankings")

market = st.selectbox(
    "Choose a market",
    ["points", "rebounds", "assists"]
)

ranking = results[
    ["player_name", f"{market}_prediction", f"{market}_error"]
].dropna()

ranking = ranking.sort_values(
    f"{market}_error",
    ascending=True
)

st.dataframe(ranking, use_container_width=True)

st.caption(
    "Early model version: predictions use the previous five games. "
    "They are statistical estimates, not guaranteed outcomes or betting advice."
)
