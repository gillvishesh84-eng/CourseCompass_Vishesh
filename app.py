from pathlib import Path
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from recommender import load_courses, build_recommender, recommend, vocabulary_summary

st.set_page_config(page_title="CourseCompass | Course Finder", page_icon="🧭", layout="wide")

st.markdown("""
<style>
.main {background: linear-gradient(180deg, #f7f9ff 0%, #ffffff 45%);}
.hero {padding: 1.35rem 1.6rem; border-radius: 18px; background: linear-gradient(120deg,#182848,#4b6cb7); color:white; margin-bottom:1rem;}
.hero h1 {color:white; margin:0; font-size:2.25rem;}
.hero p {color:#e7edff; margin:.45rem 0 0 0;}
.small-note {color:#64748b; font-size:.9rem;}
.course-card {padding:1rem 1.1rem; border:1px solid #e2e8f0; border-radius:14px; background:white; margin:.45rem 0;}
</style>
<div class="hero">
  <h1>🧭 CourseCompass</h1>
  <p>Find a course that matches what you want to learn.</p>
</div>
""", unsafe_allow_html=True)

@st.cache_data
def get_data():
    return load_courses()

@st.cache_resource
def get_model(data):
    return build_recommender(data)

courses = get_data()
vectorizer, course_matrix = get_model(courses)

st.write("Describe your learning goal in your own words. CourseCompass compares your query with the course catalogue using **TF-IDF** and **cosine similarity**.")
sample = "I want to learn Python programming and build simple automation scripts."
query = st.text_area("What would you like to learn?", value=sample, height=100,
                     placeholder="Example: I want to design attractive websites and learn front-end development...")
top_n = st.select_slider("Number of recommendations", options=[3, 5, 7], value=3)

left, right = st.columns([1, 1])
with left:
    run = st.button("✨ Find my courses", type="primary", use_container_width=True)
with right:
    st.caption("The workbook requirement is to display the top 3. You can expand the list to explore more.")

if run or "last_query" not in st.session_state:
    st.session_state["last_query"] = query
    st.session_state["last_results"] = recommend(query, courses, vectorizer, course_matrix, top_n)
elif query != st.session_state.get("last_query"):
    st.info("Your query has changed. Click **Find my courses** to refresh the recommendations.")

results = st.session_state.get("last_results")
if results is not None:
    if not query.strip():
        st.warning("Enter a learning goal to get recommendations.")
    elif results.empty or float(results["similarity"].max()) == 0:
        st.warning("No meaningful word overlap was found. Try adding specific skills, subjects or tools.")
    else:
        st.subheader("Your recommended courses")
        st.caption("Ranked by textual similarity. A score is a matching signal, not a guarantee that a course is the perfect fit.")
        for i, row in results.iterrows():
            score = float(row["similarity"])
            with st.container(border=True):
                c1, c2 = st.columns([5, 1])
                with c1:
                    st.markdown(f"**{i+1}. {row['course_title']}**")
                    st.caption(f"{row['category']}  •  Course ID: {row['course_id']}")
                    st.write(row["description"])
                with c2:
                    st.metric("Similarity", f"{score*100:.1f}%")
                    st.progress(min(max(score, 0.0), 1.0))

        chart_data = results[["course_title", "similarity"]].sort_values("similarity")
        fig, ax = plt.subplots(figsize=(9, max(2.6, len(chart_data)*0.55)))
        ax.barh(chart_data["course_title"], chart_data["similarity"] * 100)
        ax.set_xlabel("Cosine similarity (%)")
        ax.set_title("Recommendation match scores")
        ax.set_xlim(0, 100)
        ax.grid(axis="x", alpha=.2)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

st.divider()
tab1, tab2, tab3 = st.tabs(["🔁 Compare two interests", "📚 Browse catalogue", "🔬 How it works"])
with tab1:
    st.write("Enter two different learning goals and compare their top matches.")
    a, b = st.columns(2)
    with a:
        query_a = st.text_area("Learning goal A", "I want to learn Python coding and automate tasks.", key="qa")
    with b:
        query_b = st.text_area("Learning goal B", "I want to protect computers and learn about cyber attacks.", key="qb")
    if st.button("Compare recommendations"):
        ra = recommend(query_a, courses, vectorizer, course_matrix, 3)
        rb = recommend(query_b, courses, vectorizer, course_matrix, 3)
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**Goal A**")
            for _, row in ra.iterrows():
                st.write(f"{row['course_title']} · {row['similarity']*100:.1f}%")
        with col_b:
            st.markdown("**Goal B**")
            for _, row in rb.iterrows():
                st.write(f"{row['course_title']} · {row['similarity']*100:.1f}%")

with tab2:
    st.write(f"Complete catalogue: **{len(courses)} courses**")
    category = st.selectbox("Filter by category", ["All"] + sorted(courses["category"].unique().tolist()))
    view = courses if category == "All" else courses[courses["category"] == category]
    st.dataframe(view[["course_id","course_title","category","description"]], use_container_width=True, hide_index=True)

with tab3:
    st.markdown("""
    1. **Catalogue preparation:** each course title, category and description is combined into one text document.
    2. **TF-IDF:** `TfidfVectorizer` converts the course documents into weighted numerical vectors. Unigrams and bigrams are used.
    3. **Query transformation:** the student's text is transformed with the same fitted vectorizer.
    4. **Cosine similarity:** each course vector is compared with the query vector.
    5. **Ranking:** courses are sorted by similarity and the top matches are displayed.
    """)
    stats = vocabulary_summary(vectorizer, course_matrix)
    m1, m2, m3 = st.columns(3)
    m1.metric("Courses", stats["documents"])
    m2.metric("Vocabulary size", stats["vocabulary_size"])
    m3.metric("TF-IDF features", stats["features"])
    st.caption(f"TF-IDF matrix dimensions: {stats['matrix_shape'][0]} documents × {stats['matrix_shape'][1]} features.")
    st.markdown("""
    **Limitations**
    - TF-IDF depends on overlapping words. A query using different words from a course description may receive a low score even when the meaning is related.
    - TF-IDF does not understand context, intent or synonyms by itself.
    - Similarity scores are relative text-matching values, not probabilities or an objective measure of course quality.
    """)

st.divider()
st.markdown("<p class='small-note'>CourseCompass · NLP Practical Project · Submitted by Vishesh</p>", unsafe_allow_html=True)
 