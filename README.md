# CourseCompass – College Course Recommendation System

**Submitted by:** Vishesh  
**Project type:** Individual NLP practical project

## 1. Project overview
CourseCompass recommends courses from a catalogue using a student's natural-language learning goal. It implements TF-IDF vectorization and cosine similarity, ranks the courses and displays the top three recommendations. The Streamlit interface also allows users to compare two learning goals and browse the catalogue.

## 2. Workbook requirements covered
- Course catalogue with at least 10 course descriptions (18 included).
- Text input for a student's interests or learning goal.
- TF-IDF vectors for course descriptions and the query.
- Cosine similarity, ranking and top-three results.
- Change the query and compare recommendations.

## 3. Project files
- `app.py` – Streamlit user interface.
- `recommender.py` – TF-IDF and cosine similarity logic.
- `courses.csv` – 18-course sample catalogue.
- `tests/test_recommender.py` – automated checks using six tests.
- `requirements.txt` – Python dependencies.

## 4. Run the application
Use Python 3.10 or newer.

### Windows (VS Code terminal)
```bash
cd CourseCompass_Vishesh
py -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```
If `py` is not recognized, use `python` instead. Streamlit will print a local URL, usually `http://localhost:8501`.

## 5. Test the project
```bash
python -m unittest discover -s tests -v
```

### Five sample test queries
1. "I want to learn Python programming and write scripts."
2. "I want to protect computers from malware and cyber attacks."
3. "I want to build websites using HTML and CSS."
4. "I want to create neural networks and learn deep learning."
5. "I want to design user-friendly mobile app interfaces."

Expected behaviour: show up to three course matches ranked by cosine similarity. Exact scores depend on the included catalogue and vectorizer settings.

## 6. Methodology
Course title, category and description are combined into one document per course. `TfidfVectorizer` is fitted on the catalogue with English stop-word removal, unigrams and bigrams, and sublinear term frequency. The query is transformed using the same fitted vectorizer. Cosine similarity is computed between the query vector and each course vector, then courses are sorted in descending order.

## 7. Dataset source
`courses.csv` is a small, manually written illustrative catalogue created for this practical project. It is not scraped from a college or external course provider and does not claim to represent real institutional offerings.

## 8. Limitations
- TF-IDF relies on shared terms; different wording can produce a low score even when two texts are related.
- It does not understand synonyms, context or a student's full intent by itself.
- Similarity is not a probability, quality rating or guarantee of suitability. Users should review course details before choosing.

## 9. Ethical and practical note
The tool is a decision-support prototype. It does not collect personal data, make admissions decisions or guarantee educational outcomes.
