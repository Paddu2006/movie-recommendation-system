# Movie Recommendation System

A content-based movie recommendation system built using TF-IDF and cosine similarity — trained on 4,800 real movies from TMDB.

## Overview

With thousands of movies available on streaming platforms, people spend more time searching than watching. This project builds a recommendation engine that suggests movies based on content similarity — the same technique used by Netflix and Amazon Prime.

## How It Works

The system analyses movie overviews, genres and keywords using TF-IDF vectorization, then computes cosine similarity between all movies to find the most similar ones.

## Sample Recommendations

### The Dark Knight
| Movie | Rating |
|-------|--------|
| The Dark Knight Rises | 7.6 |
| Batman Begins | 7.5 |
| Batman Returns | 6.7 |

### Avatar
| Movie | Rating |
|-------|--------|
| Aliens | 7.7 |
| Alien | 7.9 |
| Spaceballs | 6.7 |

## Charts

### Top 10 Highest Rated Movies
![Top Rated](top_rated.png)

### Top 10 Most Popular Movies
![Most Popular](most_popular.png)

## How to Run

```bash
git clone https://github.com/Paddu2006/movie-recommendation-system.git
cd movie-recommendation-system
pip install pandas numpy scikit-learn matplotlib
python recommender.py
```

## Tech Stack
Python, Pandas, Scikit-learn, TF-IDF, Cosine Similarity, Matplotlib

## Dataset
TMDB 5000 Movie Dataset — Kaggle

## What I Learned
- How content-based filtering works
- How TF-IDF converts text into numerical vectors
- How cosine similarity measures content closeness
- How Netflix-style recommendations are built from scratch

## License
MIT License