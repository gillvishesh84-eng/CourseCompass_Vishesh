"""Core TF-IDF course recommendation logic for CourseCompass."""
from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

REQUIRED_COLUMNS = {"course_id", "course_title", "category", "description"}

def load_courses(path=None):
    """Load the course catalogue and validate its structure."""
    if path is None:
        path = Path(__file__).with_name("courses.csv")
    df = pd.read_csv(path).fillna("")
    missing = REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Course catalogue is missing columns: {sorted(missing)}")
    if len(df) < 10:
        raise ValueError("The course catalogue must contain at least 10 courses.")
    return df

def build_recommender(courses):
    """Fit TF-IDF on the catalogue descriptions and return vectorizer + matrix."""
    corpus = (
        courses["course_title"].astype(str) + " " +
        courses["category"].astype(str) + " " +
        courses["description"].astype(str)
    )
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        sublinear_tf=True
    )
    matrix = vectorizer.fit_transform(corpus)
    return vectorizer, matrix

def recommend(query, courses, vectorizer, course_matrix, top_n=3):
    """Return ranked recommendations with cosine similarity scores."""
    query = str(query).strip()
    if not query:
        return pd.DataFrame(columns=list(courses.columns) + ["similarity"])
    query_vector = vectorizer.transform([query])
    scores = cosine_similarity(query_vector, course_matrix).flatten()
    result = courses.copy()
    result["similarity"] = scores
    result = result.sort_values(
        ["similarity", "course_title"], ascending=[False, True]
    ).head(top_n).reset_index(drop=True)
    return result

def vocabulary_summary(vectorizer, matrix):
    return {
        "vocabulary_size": len(vectorizer.vocabulary_),
        "documents": matrix.shape[0],
        "features": matrix.shape[1],
        "matrix_shape": matrix.shape,
    }
