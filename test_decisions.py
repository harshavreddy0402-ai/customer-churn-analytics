"""Boundary cases for Retention capacity."""
import unittest
import portal


class DecisionTests(unittest.TestCase):
    def test_empty_snapshot(self):
        self.assertEqual(list(portal.decision_rows([])), [])

    def test_boundary_and_render(self):
        rows = [dict(customer_id=i, risk=0.5, actual=0) for i in range(3)]
        result = list(portal.decision_rows(rows))
        self.assertIsNone(result[0]["lift"])
        self.assertEqual(result[0]["recall"], "—")
        self.assertEqual(result[-1]["contacted"], 3)
        app = portal.project("Test", "", "#000", "fixture", {
            "risk": portal.page("Source", "", rows=rows)})
        portal.add_analysis(app)
        self.assertIn("Retention capacity", portal.render(app, {"page":"analysis"}))


if __name__ == "__main__":
    unittest.main()
