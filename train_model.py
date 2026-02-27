
import pandas as pd
import joblib
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Load dataset
ratings = pd.read_csv("ratings.csv")

# Create user-item matrix
user_movie_matrix = ratings.pivot_table(index='userId', columns='movieId', values='rating').fillna(0)

# Compute similarity matrix
similarity = cosine_similarity(user_movie_matrix)

# Save model objects
joblib.dump(user_movie_matrix, "user_movie_matrix.pkl")
joblib.dump(similarity, "similarity_matrix.pkl")

print("Model trained and saved successfully!")
