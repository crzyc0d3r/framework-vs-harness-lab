import unittest

from tax import add_tax


class TestTax(unittest.TestCase):
    def test_add_tax(self):
        self.assertAlmostEqual(add_tax(100.0, 0.08), 108.0)


if __name__ == "__main__":
    unittest.main()
