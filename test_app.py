import unittest
import json
import re
from fastapi.testclient import TestClient
import app as my_app

class TestRecommenderApp(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(my_app.app)
        
    def test_catalog_load(self):
        self.assertEqual(len(my_app.catalog_data), 377)
        
    def test_test_type_rules(self):
        svar_item = {"name": "SVAR - Spoken English (US) (New)", "keys": ["Simulations"]}
        self.assertEqual(my_app.get_test_type(svar_item), "K")
        
        dev_report = {"name": "Global Skills Development Report", "keys": ["Ability & Aptitude", "Development & 360"]}
        self.assertEqual(my_app.get_test_type(dev_report), "D")
        
        cognitive = {"name": "Verify G+", "keys": ["Ability & Aptitude"]}
        self.assertEqual(my_app.get_test_type(cognitive), "A")
        
        multi = {"name": "Customer Service", "keys": ["Simulations", "Biodata & Situational Judgment"]}
        self.assertEqual(my_app.get_test_type(multi), "B,S")
        
    def test_format_languages(self):
        self.assertEqual(my_app.format_languages(["English"]), "English")
        self.assertEqual(my_app.format_languages(["English", "French", "Spanish", "German"]), "English, French, Spanish, German")
        self.assertEqual(
            my_app.format_languages(["English", "French", "Spanish", "German", "Dutch"]),
            "English, French, Spanish, German _(+1 more)_"
        )
        
    def test_format_duration(self):
        self.assertEqual(my_app.format_duration("30 minutes"), "30 minutes")
        self.assertEqual(my_app.format_duration(""), "—")
        self.assertEqual(my_app.format_duration("   "), "—")
        
    def test_search(self):
        results = my_app.searcher.search("Java developer", top_k=5)
        self.assertTrue(any("java" in r["name"].lower() for r in results))
        
    def test_make_markdown_table(self):
        recs = [
            my_app.Recommendation(
                name="Occupational Personality Questionnaire OPQ32r",
                url="https://www.shl.com/products/product-catalog/view/occupational-personality-questionnaire-opq32r/",
                test_type="P"
            )
        ]
        table = my_app.make_markdown_table(recs)
        self.assertIn("| 1 | Occupational Personality Questionnaire OPQ32r | P |", table)
        self.assertIn("<https://www.shl.com/products/product-catalog/view/occupational-personality-questionnaire-opq32r/>", table)
        
    def test_health_endpoint(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})

if __name__ == "__main__":
    unittest.main()
