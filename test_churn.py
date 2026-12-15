import unittest
from churn import generate,train
class ChurnTest(unittest.TestCase):
    def test_reproducible_holdout(self):
        rows=generate()
        self.assertEqual(rows,generate())
        metrics,scores=train(rows)
        self.assertEqual(metrics["train_rows"]+metrics["holdout_rows"],len(rows))
        self.assertEqual(len(scores),metrics["holdout_rows"])
        self.assertEqual(len({r["customer_id"] for r in scores}),len(scores))
        self.assertGreater(metrics["roc_auc"],.5)
        self.assertTrue(all(0<=s["risk"]<=1 for s in scores))
        self.assertEqual(sum(map(sum,metrics["confusion_matrix"])),len(scores))
    def test_duplicate_customer_rejected(self):
        rows=generate(100)
        with self.assertRaises(ValueError):train(rows+[rows[0]])
