import streamlit as st
import pickle
import requests

movies = pickle.load(open('movies.pkl','rb'))
similarity = pickle.load(open('similarity.pkl','rb'))

def recommend(movie):
    index = movies[movies['title'] == movie].index[0]
    distances = list(enumerate(similarity[index]))
    movies_list = sorted(distances, key=lambda x: x[1], reverse=True)[1:6]

    recommended_movies = []
    recommended_movie_ids = []

    for i in movies_list:
        recommended_movies.append(movies.iloc[i[0]].title)
        recommended_movie_ids.append(movies.iloc[i[0]].id)

    return recommended_movies, recommended_movie_ids




# Movie poster 
def fetch_poster(id):
    api_key = "e301badc84782efde83926e7d13e6d7e"
    url = f"https://api.themoviedb.org/3/movie/{id}?api_key={api_key}&language=en-US"
    data = requests.get(url)
    data = data.json()
    poster_path = data.get('poster_path')
    if poster_path:
        return "https://image.tmdb.org/t/p/w500/" + poster_path
    return None


# UI Interface

st.title("🎬 Movie Recommender System")

selected_movie = st.selectbox("Select a movie", movies['title'].values)

if st.button("Recommend"):
    names, ids = recommend(selected_movie)   # ✅ unpack correctly
    cols = st.columns(5)
    for i in range(5):
        with cols[i]:
            st.text(names[i])
            poster = fetch_poster(ids[i])
            if poster:
                st.image(poster)