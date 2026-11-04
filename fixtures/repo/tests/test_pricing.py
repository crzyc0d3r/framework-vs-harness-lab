import unittest

from pricing import apply_discount, line_total


class TestPricing(unittest.TestCase):
    def test_discount_applied_once(self):
        self.assertEqual(apply_discount(100.0, 10), 90.0)

    def test_line_total_rounds_to_cents(self):
        self.assertEqual(line_total(3, 0.1), 0.3)
        self.assertEqual(line_total(7, 19.99, 15), 118.94)


if __name__ == "__main__":
    unittest.main()
