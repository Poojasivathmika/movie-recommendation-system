import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
movies = pd.read_csv("movies.csv")

# Keep required columns
movies = movies[['title', 'overview']]

# Remove missing values
movies.dropna(inplace=True)

# Convert text into vectors
cv = CountVectorizer(
    max_features=2000,
    stop_words='english'
)

vectors = cv.fit_transform(
    movies['overview']
).toarray()

# Calculate similarity
similarity = cosine_similarity(vectors)

# Recommendation function
def recommend(movie):

    movie_index = movies[
        movies['title'] == movie
    ].index[0]

    distances = similarity[movie_index]

    movies_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    recommended_movies = []

    for i in movies_list:
        recommended_movies.append(
            movies.iloc[i[0]].title
        )

    return recommended_movies

# Streamlit UI
st.title("Movie Recommendation System")

selected_movie = st.selectbox(
    "Select a movie",
    movies['title'].values
)

if st.button("Recommend"):

    recommendations = recommend(
        selected_movie
    )

    for movie in recommendations:
        st.write(movie)