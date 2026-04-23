# Movie Recommendation System
# By Padma Shree
# Project 17 of 25

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Step 1 - Load data
print("=== MOVIE RECOMMENDATION SYSTEM ===")
df = pd.read_csv(r"C:\Users\Padma shree jena\Desktop\PadduDS_Journey\05_resources\datasets\tmdb_5000_movies.csv")

print("Total movies:", len(df))
print("Columns:", df.columns.tolist())
print("\nFirst 5 movies:")
print(df[["title", "genres", "vote_average"]].head())

# Step 2 - Prepare data
df = df[["title", "overview", "genres", "keywords", "vote_average", "popularity"]].dropna()
df["content"] = df["overview"] + " " + df["genres"] + " " + df["keywords"]

print(f"\nClean movies: {len(df)}")

# Step 3 - Build recommendation engine
print("\n=== BUILDING RECOMMENDATION ENGINE ===")
tfidf = TfidfVectorizer(stop_words="english", max_features=5000)
tfidf_matrix = tfidf.fit_transform(df["content"])
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
print("Recommendation engine built!!")

# Step 4 - Recommendation function
def get_recommendations(title, n=5):
    if title not in df["title"].values:
        return f"Movie '{title}' not found!"
    
    idx = df[df["title"] == title].index[0]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:n+1]
    movie_indices = [i[0] for i in sim_scores]
    
    recommendations = df.iloc[movie_indices][["title", "vote_average", "popularity"]]
    return recommendations

# Step 5 - Get recommendations
print("\n=== RECOMMENDATIONS FOR: The Dark Knight ===")
recs = get_recommendations("The Dark Knight")
print(recs)

print("\n=== RECOMMENDATIONS FOR: Inception ===")
recs2 = get_recommendations("Inception")
print(recs2)

print("\n=== RECOMMENDATIONS FOR: Avatar ===")
recs3 = get_recommendations("Avatar")
print(recs3)

# Step 6 - Charts
# Chart 1 - Top rated movies
top_rated = df.nlargest(10, "vote_average")[["title", "vote_average"]]
plt.figure(figsize=(12,6))
plt.barh(top_rated["title"], top_rated["vote_average"], color="gold")
plt.title("Top 10 Highest Rated Movies")
plt.xlabel("Rating")
plt.tight_layout()
plt.savefig(r"C:\Users\Padma shree jena\Desktop\PadduDS_Journey\04_capstone\movie_recommender\top_rated.png")
plt.show()
print("Chart 1 saved!!")

# Chart 2 - Most popular movies
top_popular = df.nlargest(10, "popularity")[["title", "popularity"]]
plt.figure(figsize=(12,6))
plt.barh(top_popular["title"], top_popular["popularity"], color="blue")
plt.title("Top 10 Most Popular Movies")
plt.xlabel("Popularity Score")
plt.tight_layout()
plt.savefig(r"C:\Users\Padma shree jena\Desktop\PadduDS_Journey\04_capstone\movie_recommender\most_popular.png")
plt.show()
print("Chart 2 saved!!")

print("\nRecommendation system complete!!")