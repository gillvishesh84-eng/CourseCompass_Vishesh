import unittest
from pathlib import Path
from recommender import load_courses, build_recommender, recommend

class CourseCompassTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.courses = load_courses(Path(__file__).resolve().parents[1] / "courses.csv")
        cls.vectorizer, cls.matrix = build_recommender(cls.courses)

    def test_catalogue_has_at_least_ten_courses(self):
        self.assertGreaterEqual(len(self.courses), 10)

    def test_python_query_ranks_python_course_first(self):
        result = recommend("I want to learn Python programming and write scripts", self.courses,
                           self.vectorizer, self.matrix, 3)
        self.assertEqual(result.iloc[0]["course_title"], "Python Programming for Beginners")

    def test_cybersecurity_query_ranks_cybersecurity_course_first(self):
        result = recommend("I want to learn cyber security, malware and network protection",
                           self.courses, self.vectorizer, self.matrix, 3)
        self.assertEqual(result.iloc[0]["course_title"], "Cybersecurity Essentials")

    def test_web_query_ranks_web_course_first(self):
        result = recommend("I want to build websites using HTML and CSS",
                           self.courses, self.vectorizer, self.matrix, 3)
        self.assertEqual(result.iloc[0]["course_title"], "Web Development with HTML and CSS")

    def test_empty_query_returns_empty_results(self):
        result = recommend("   ", self.courses, self.vectorizer, self.matrix, 3)
        self.assertTrue(result.empty)

    def test_top_three_count(self):
        result = recommend("I want to learn machine learning and neural networks",
                           self.courses, self.vectorizer, self.matrix, 3)
        self.assertEqual(len(result), 3)

if __name__ == "__main__":
    unittest.main()
