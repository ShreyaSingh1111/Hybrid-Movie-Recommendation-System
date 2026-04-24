import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import mean_squared_error
import numpy as np

# ================== HOLLYWOOD ==================
movies_h = pd.read_csv("movies.csv")
ratings = pd.read_csv("ratings.csv")

cv_h = CountVectorizer()
matrix_h = cv_h.fit_transform(movies_h['genres'])
content_similarity_h = cosine_similarity(matrix_h)

user_movie = ratings.pivot_table(index='userId', columns='movieId', values='rating').fillna(0)
user_similarity = cosine_similarity(user_movie)

def hybrid_recommend(movie, user_id):
    index = movies_h[movies_h['title'] == movie].index[0]

    distances = list(enumerate(content_similarity_h[index]))
    content_list = [movies_h.iloc[i[0]].movieId for i in sorted(distances, key=lambda x: x[1], reverse=True)[1:10]]

    similar_users = list(enumerate(user_similarity[user_id-1]))
    similar_users = sorted(similar_users, key=lambda x: x[1], reverse=True)[1:6]

    recommended_movies = set()
    for user in similar_users:
        movies_watched = ratings[ratings['userId'] == user[0]+1]['movieId']
        recommended_movies.update(movies_watched)

    final = list(set(content_list + list(recommended_movies)))[:5]

    result = []
    for movie_id in final:
        title = movies_h[movies_h['movieId'] == movie_id]['title'].values[0]
        result.append(title)

    return result

# -------- RMSE --------
def calculate_rmse():
    predicted_ratings = np.dot(user_similarity, user_movie)

    actual = user_movie.values.flatten()
    predicted = predicted_ratings.flatten()

    mask = actual > 0

    rmse = np.sqrt(mean_squared_error(actual[mask], predicted[mask]))
    return round(rmse, 3)

# ================== BOLLYWOOD ==================
movies_b = pd.read_csv("movies_data.csv")

movies_b.rename(columns={
    'Name': 'title',
    'Genre': 'genres'
}, inplace=True)

movies_b['genres'] = movies_b['genres'].astype(str)

cv_b = CountVectorizer()
matrix_b = cv_b.fit_transform(movies_b['genres'])
similarity_b = cosine_similarity(matrix_b)

def recommend_bollywood(movie):
    index = movies_b[movies_b['title'] == movie].index[0]
    distances = list(enumerate(similarity_b[index]))
    movies_list = sorted(distances, key=lambda x: x[1], reverse=True)[1:6]

    result = []
    for i in movies_list:
        result.append(movies_b.iloc[i[0]].title)

    return result