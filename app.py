
from flask import Flask, render_template, request
import joblib
import numpy as np
import os

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

user_movie_matrix = joblib.load(os.path.join(BASE_DIR, "user_movie_matrix.pkl"))
similarity_matrix = joblib.load(os.path.join(BASE_DIR, "similarity_matrix.pkl"))

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/recommend', methods=['POST'])
def recommend():
    user_id = int(request.form['user_id'])
    
    if user_id not in user_movie_matrix.index:
        return render_template("result.html", result="User not found in dataset.")
    
    user_index = user_movie_matrix.index.tolist().index(user_id)
    similarity_scores = list(enumerate(similarity_matrix[user_index]))
    similarity_scores = sorted(similarity_scores, key=lambda x: x[1], reverse=True)
    
    similar_users = [user_movie_matrix.index[i[0]] for i in similarity_scores[1:6]]
    
    recommended_movies = []
    for sim_user in similar_users:
        movies = user_movie_matrix.loc[sim_user]
        top_movies = movies[movies > 3].index.tolist()
        recommended_movies.extend(top_movies)
    
    recommended_movies = list(set(recommended_movies))[:5]
    
    return render_template("result.html", result=f"Recommended Movies IDs: {recommended_movies}")

if __name__ == "__main__":
    app.run(debug=True)
