import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from difflib import get_close_matches
import numpy as np

# Load ratings
u_cols = ['user_id', 'movie_id', 'rating', 'timestamp']
ratings = pd.read_csv("ml-100k/u.data", sep='\t', names=u_cols, encoding='latin-1')

# Load movies
m_cols = ['movie_id', 'title', 'release_date', 'video_release_date', 'imdb_url', 'unknown',
          'Action', 'Adventure', 'Animation', 'Children', 'Comedy', 'Crime', 'Documentary',
          'Drama', 'Fantasy', 'Film-Noir', 'Horror', 'Musical', 'Mystery', 'Romance', 'Sci-Fi',
          'Thriller', 'War', 'Western']
movies = pd.read_csv("ml-100k/u.item", sep='|', names=m_cols, encoding='latin-1')

# Merge datasets
movie_data = pd.merge(ratings, movies[['movie_id', 'title']], on='movie_id')

# Create pivot table (user-item matrix)
user_movie_matrix = movie_data.pivot_table(index='user_id', columns='title', values='rating')

# Fill NaNs with 0 for similarity
movie_similarity = cosine_similarity(user_movie_matrix.T.fillna(0))
movie_similarity_df = pd.DataFrame(movie_similarity, index=user_movie_matrix.columns, columns=user_movie_matrix.columns)

user_similarity = cosine_similarity(user_movie_matrix.fillna(0))
user_similarity_df = pd.DataFrame(user_similarity, index=user_movie_matrix.index, columns=user_movie_matrix.index)

def fuzzy_find_movie(query):
    """Finds closest matching movie title."""
    matches = get_close_matches(query, user_movie_matrix.columns, n=1, cutoff=0.5)
    return matches[0] if matches else None

def hybrid_recommend(user_id, liked_movies, weight_movie=0.6, weight_user=0.4, n=10):
    if user_id not in user_movie_matrix.index:
        print(f"User {user_id} not found in dataset.")
        return
    
    # --- Part 1: Movie-based similarity ---
    sim_scores = pd.Series(0, index=user_movie_matrix.columns)
    for movie in liked_movies:
        found_movie = fuzzy_find_movie(movie)
        if found_movie:
            sim_scores += movie_similarity_df[found_movie]
        else:
            print(f"No close match found for '{movie}'. Skipping it.")
    
    # Normalize
    sim_scores /= max(len(liked_movies), 1)

    # --- Part 2: User-based collaborative filtering ---
    similar_users = user_similarity_df[user_id].sort_values(ascending=False)[1:6].index
    similar_users_ratings = user_movie_matrix.loc[similar_users]
    mean_ratings = similar_users_ratings.mean(axis=0)

    # --- Part 3: Combine with adjustable weights ---
    hybrid_scores = (weight_movie * sim_scores) + (weight_user * mean_ratings)

    # Remove already seen movies
    seen_movies = user_movie_matrix.loc[user_id].dropna().index
    hybrid_scores = hybrid_scores.drop(seen_movies, errors='ignore')

    # Sort
    recommendations = hybrid_scores.sort_values(ascending=False)[:n]

    print(f"\nTop {n} hybrid recommendations for User {user_id} based on movies {liked_movies}:")
    for movie, score in recommendations.items():
        print(f"- {movie} (score: {score:.2f})")

# Interactive loop
while True:
    try:
        user_input = input("\nEnter your user ID (1–943) or 'quit' to exit: ")
        if user_input.lower() == 'quit':
            break
        user_id = int(user_input)

        liked_movies = input("Enter movies you like (comma-separated, partial names OK): ").split(",")
        liked_movies = [m.strip() for m in liked_movies if m.strip() != ""]

        wm = input("Enter movie similarity weight (default 0.6): ").strip()
        wu = input("Enter user similarity weight (default 0.4): ").strip()

        wm = float(wm) if wm else 0.6
        wu = float(wu) if wu else 0.4

        if wm + wu != 1:
            print("⚠️ Weights don't sum to 1, normalizing them.")
            total = wm + wu
            wm /= total
            wu /= total

        hybrid_recommend(user_id, liked_movies, weight_movie=wm, weight_user=wu)
    except ValueError:
        print("Please enter a valid number for user ID or weights.")