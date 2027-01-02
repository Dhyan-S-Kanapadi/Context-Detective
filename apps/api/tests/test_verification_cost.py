"""The paid evaluation planner runs entirely offline."""
import unittest
from app.verification_cost import BudgetLedger, RATES, scenarios


class CostTests(unittest.TestCase):
    def test_scenario_standard_rates_exact(self):
        result = scenarios(4000, 1000, 1000, 200)
        rows = {r["model"]: r for r in result["models"]}
        self.assertEqual(rows["gpt-6-luna"]["all_investigations_usd"], "0.9")
        self.assertEqual(rows["deepseek-flash"]["all_investigations_usd"], "2.4")
        self.assertEqual(rows["gemini-3.5-flash-lite"]["all_investigations_usd"], "3.7")
        self.assertEqual(rows["gpt-6.1-terra"]["selective_paid_calls_usd"], "1.8")
        self.assertEqual(rows["gemini-4-hydrogen"]["selective_paid_calls_usd"], "2.7")

    def test_invalid_counts(self):
        for count in (-1, True, 1.1, 100001):
            with self.subTest(count=count), self.assertRaises(ValueError):
                RATES["gpt-6-luna"].cost(count, 0)
        with self.assertRaises(ValueError):
            scenarios(1, 1, 10, 11)

    def test_denied_before_reservation(self):
        ledger = BudgetLedger(899999, 3)
        with self.assertRaises(ValueError):
            ledger.reserve("gpt-6-luna", 4000, 1000)
        self.assertEqual(ledger.attempts, 0)
        self.assertEqual(ledger.spent, 0)

    def test_settle_releases_unused_estimate(self):
        ledger = BudgetLedger(900000, 2)
        r = ledger.reserve("gpt-6-luna", 4000, 1000)
        self.assertEqual(ledger.reserved, 900000)
        with self.assertRaises(ValueError):
            ledger.reserve("gpt-6-luna", 1, 1)
        self.assertEqual(ledger.settle(r, 2000, 500), 450000)
        self.assertEqual(ledger.reserved, 0)
        second = ledger.reserve("gpt-6-luna", 2000, 500)
        self.assertEqual(ledger.settle(second, 2000, 500), 450000)
        self.assertEqual(ledger.spent, ledger.budget)
        with self.assertRaises(ValueError):
            ledger.reserve("gpt-6-luna", 1, 1)

    def test_unknown_charge_retains_reservation_and_halts(self):
        ledger = BudgetLedger(1800000, 2)
        r = ledger.reserve("gpt-6-luna", 4000, 1000)
        ledger.uncertain(r)
        self.assertTrue(ledger.halted)
        self.assertEqual(ledger.reserved, 900000)
        with self.assertRaises(ValueError):
            ledger.reserve("gpt-6-luna", 4000, 1000)
        with self.assertRaises(ValueError):
            ledger.settle(r, 10, 1)

    def test_overrun_accounted_and_stops(self):
        ledger = BudgetLedger(900000, 2)
        r = ledger.reserve("gpt-6-luna", 4000, 1000)
        self.assertEqual(ledger.settle(r, 4000, 1100), 950000)
        self.assertEqual(ledger.spent, 950000)
        self.assertTrue(ledger.halted)

    def test_bad_usage_halts_and_does_not_refund(self):
        ledger = BudgetLedger(1800000, 2)
        r = ledger.reserve("gpt-6-luna", 4000, 1000)
        with self.assertRaises(ValueError):
            ledger.settle(r, 2000, -1)
        self.assertTrue(ledger.halted)
        self.assertEqual(ledger.reserved, 900000)

    def test_no_double_settlement(self):
        ledger = BudgetLedger(1800000, 2)
        r = ledger.reserve("gpt-6-luna", 4000, 1000)
        ledger.settle(r, 2000, 500)
        with self.assertRaises(ValueError):
            ledger.settle(r, 2000, 500)
        self.assertEqual(ledger.spent, 450000)

    def test_attempt_limit_even_with_remaining_budget(self):
        ledger = BudgetLedger(1800000, 1)
        r = ledger.reserve("gpt-6-luna", 4000, 1000)
        ledger.settle(r, 1000, 100)
        self.assertLess(ledger.spent, ledger.budget)
        with self.assertRaises(ValueError):
            ledger.reserve("gpt-6-luna", 1, 1)

    def test_no_reservation_cannot_settle_or_halt(self):
        ledger = BudgetLedger(1800000, 1)
        with self.assertRaises(ValueError):
            ledger.settle(None, 0, 0)
        with self.assertRaises(ValueError):
            ledger.uncertain(None)
        self.assertFalse(ledger.halted)


if __name__ == "__main__":
    unittest.main()
