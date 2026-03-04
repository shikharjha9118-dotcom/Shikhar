import numpy as np
import pandas as pd
import ast
import streamlit as st
import pickle


movies= pd.read_csv('tmdb_5000_movies.csv')
credits=pd.read_csv('tmdb_5000_credits.csv')
credits.head(3)
movies.shape
movies=movies.merge(credits,on='title')
movies.shape
movies.head(3)
movies=movies[['id','original_language','title','keywords','overview','genres','tagline','cast','crew']]
movies.head(2)
movies.info()
movies.isnull().sum()
movies.dropna(inplace=True)
movies.isnull().sum()
movies.head(2)
movies.duplicated().sum()
movies.head(2)
movies['keywords'].head(2)
movies['genres'].head(2)
movies['cast'].head(2)
movies.head()

def convert_name(obj):
  a=[]
  for i in ast.literal_eval(obj):
    a.append(i['name'])
  return a

def convert_charc(ob):
  b=[]
  for i in ast.literal_eval(ob):
    b.append(i['name'])
  return b

def convert_direc(obje):
  c=[]
  for i in ast.literal_eval(obje):
    if(i['job']=='Director'):
      c.append(i['name'])
    if(i['job']=='Story'):
      c.append(i['name'])
  return c

movies['genres']=movies['genres'].apply(convert_name)
movies['keywords']=movies['keywords'].apply(convert_name)
movies['cast']=movies['cast'].apply(convert_charc)
movies['crew']=movies['crew'].apply(convert_direc)
movies['crew'].head()
movies.head()
movies['overview']=movies['overview'].apply(lambda x:x.split())
movies['tagline']=movies['tagline'].apply(lambda x:x.split())
movies['overview']=movies['overview'].apply(lambda x:[i.replace(" ","") for i in x])
movies['tagline']=movies['tagline'].apply(lambda x:[i.replace(" ","") for i in x])
movies['genres']=movies['genres'].apply(lambda x:[i.replace(" ","") for i in x])
movies['crew']=movies['crew'].apply(lambda x:[i.replace(" ","") for i in x])
movies['cast']=movies['cast'].apply(lambda x:[i.replace(" ","") for i in x])
movies['keywords']=movies['keywords'].apply(lambda x:[i.replace(" ","") for i in x])
movies.head()

movies['tagline'] = movies['genres']+ movies['overview'] + movies['tagline'] + movies['keywords'] +movies['cast'] + movies['crew']
movies['tagline'].head()
m=movies[['id','title','tagline']].copy()
m.head()
m['tagline']=m['tagline'].apply(lambda x:" ".join(x))
m['tagline']=m['tagline'].apply(lambda x:x.lower())

import nltk
from nltk.stem.porter import PorterStemmer
ps= PorterStemmer()

def stem(text):
  s= []
  for i in text.split():
    s.append(ps.stem(i))
  return " ".join(s)

m['tagline']=m['tagline'].apply(stem)
m['tagline'].head()

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

cv=CountVectorizer(max_features=8000, stop_words='english')
vectors=cv.fit_transform(m['tagline']).toarray()
similarity=cosine_similarity(vectors)

def predict(input_movie):
  index=m[m['title']==input_movie].index[0]
  l=enumerate(similarity[index])
  sp=list(sorted(l,reverse=True, key=lambda x:x[1]))
  output_movie=[]
  for i in sp[1:6]:
    output_movie.append(m.iloc[i[0]].title)
  return output_movie

st.title("🎬 Movie Recommender System")

selected_movie = st.selectbox(
    "Select a movie:",
    m['title'].values
)

# Button
if st.button("Recommend"):
    recommendations = predict(selected_movie)

    st.subheader("Top 5 Recommendations:")
    
    for movie in recommendations:
        st.write("👉", movie)

  



# Dump Files
pickle.dump(m, open('movies.pkl','wb'))
pickle.dump(similarity, open('similarity.pkl','wb'))




