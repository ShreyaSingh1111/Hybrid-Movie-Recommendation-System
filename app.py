import streamlit as st
from main import hybrid_recommend, recommend_bollywood, calculate_rmse
import pandas as pd

# ------------------ PAGE CONFIG ------------------
st.set_page_config(page_title="Hybrid Recommender", page_icon="🎬")

# ------------------ TITLE ------------------
st.markdown("<h1 style='text-align: center; color: #ff4b4b;'>🎬 Hybrid Movie Recommendation System</h1>", unsafe_allow_html=True)

# ------------------ DATASET SELECTION ------------------
dataset_choice = st.selectbox("Choose Dataset", ["Hollywood (Hybrid)", "Bollywood (Content-Based)"])

# ================== HOLLYWOOD ==================
if "Hollywood" in dataset_choice:

    movies = pd.read_csv("movies.csv")

    # 🔍 SEARCH BAR
    search = st.text_input("🔍 Search Movie")

    movie_list = movies[movies['title'].str.contains(search, case=False, na=False)]

    if not movie_list.empty:
        movie_name = st.selectbox("Select Movie", movie_list['title'].values)
    else:
        st.warning("No movie found")
        movie_name = None

    user_id = st.number_input("👤 Enter User ID", min_value=1, max_value=610, value=1)

    if st.button("✨ Recommend Movies") and movie_name:
        result = hybrid_recommend(movie_name, user_id)

        st.subheader("Recommended Movies:")
        for movie in result:
            st.write(f"🎬 {movie}")
            st.caption("✔ Similar genre OR ✔ Liked by similar users")

    # 📊 RMSE BUTTON
    if st.button("📊 Show Model Accuracy"):
        rmse = calculate_rmse()
        st.success(f"Model RMSE: {rmse}")

# ================== BOLLYWOOD ==================
else:

    movies = pd.read_csv("movies_data.csv")

    movies.rename(columns={
        'Name': 'title'
    }, inplace=True)

    # 🔍 SEARCH BAR
    search = st.text_input("🔍 Search Bollywood Movie")

    movie_list = movies[movies['title'].str.contains(search, case=False, na=False)]

    if not movie_list.empty:
        movie_name = st.selectbox("Select Movie", movie_list['title'].values)
    else:
        st.warning("No movie found")
        movie_name = None

    if st.button("✨ Recommend Movies") and movie_name:
        result = recommend_bollywood(movie_name)

        st.subheader("Recommended Bollywood Movies:")
        for movie in result:
            st.write(f"🎬 {movie}")
            st.caption("✔ Similar genre movies")