"""Offline paid-verifier cost planning and conservative session accounting.

No network client, credentials, provider enablement or runtime integration.
Rates are a dated scenario snapshot, not a billing authorization or a bound on
a vendor invoice. Actual provider-specific token limits/usage must be verified
before any paid evaluation. All output includes reasoning tokens.
"""
from dataclasses import dataclass
from decimal import Decimal
import argparse
import json

NANODOLLARS_PER_USD = 1_000_000_000
MAX_TOKENS = 100_000
MAX_CASES = 10_000
RATE_DATE = "2026-12-29"


def _tokens(value):
    if type(value) is not int or not 0 <= value <= MAX_TOKENS:
        raise ValueError("invalid token count")
    return value


def _positive_int(value, maximum):
    if type(value) is not int or not 1 <= value <= maximum:
        raise ValueError("invalid positive bound")
    return value


@dataclass(frozen=True)
class Rate:
    model: str
    input_nusd: int  # USD/million tokens x 1000
    output_nusd: int
    source: str

    def cost(self, input_tokens: int, output_tokens: int) -> int:
        return _tokens(input_tokens) * self.input_nusd + _tokens(output_tokens) * self.output_nusd


# Uncached standard, short context; no promotional discounts.
# DeepSeek peak rates used even for off-peak scenarios.
RATES = {
    r.model: r for r in (
        Rate("gpt-6-luna", 100, 500, "https://developers.openai.com/api/docs/pricing"),
        Rate("gpt-6.1-terra", 1000, 5000, "https://developers.openai.com/api/docs/pricing"),
        Rate("gemini-3.5-flash-lite", 300, 2500, "https://ai.google.dev/gemini-api/docs/pricing"),
        Rate("gemini-4-hydrogen", 1500, 7500, "https://ai.google.dev/gemini-api/docs/pricing"),
        Rate("deepseek-flash", 300, 1200, "https://api-docs.deepseek.com/quick_start/pricing/"),
    )
}


def usd(nusd):
    return format(Decimal(nusd) / NANODOLLARS_PER_USD, "f")


@dataclass(frozen=True)
class Reservation:
    attempt_id: int
    rate: Rate
    max_input: int
    max_output: int
    amount: int


class BudgetLedger:
    """Single-process sequential evaluation, not a production distributed quota.

    Reserve the full uncached estimate before a call. Require trusted actual
    billable counts to settle; on uncertainty retain the reservation and halt.
    If actual usage exceeds promised bounds, account for it and halt. Never
    refund an ambiguous request or retry automatically. Not thread-safe.
    """
    def __init__(self, budget_nusd: int, max_attempts: int):
        self.budget = _positive_int(budget_nusd, 10_000 * NANODOLLARS_PER_USD)
        self.max_attempts = _positive_int(max_attempts, MAX_CASES)
        self.attempts = self.spent = 0
        self.pending = None
        self.halted = False

    @property
    def reserved(self):
        return self.pending.amount if self.pending else 0

    def reserve(self, model: str, max_input: int, max_output: int) -> Reservation:
        if self.halted or self.pending or self.attempts >= self.max_attempts:
            raise ValueError("evaluation halted or attempt limit reached")
        rate = RATES[model]
        _positive_int(max_input, MAX_TOKENS)
        _positive_int(max_output, MAX_TOKENS)
        amount = rate.cost(max_input, max_output)
        if self.spent + amount > self.budget:
            raise ValueError("estimated budget exhausted")
        self.attempts += 1
        self.pending = Reservation(self.attempts, rate, max_input, max_output, amount)
        return self.pending

    def settle(self, reservation: Reservation, input_tokens: int, output_tokens: int) -> int:
        if self.halted or self.pending is None or reservation is not self.pending:
            raise ValueError("no matching active reservation")
        try:
            actual = reservation.rate.cost(input_tokens, output_tokens)
        except ValueError:
            self.halted = True  # retain the worst-case estimate
            raise
        self.spent += actual
        self.pending = None
        if input_tokens > reservation.max_input or output_tokens > reservation.max_output or self.spent > self.budget:
            self.halted = True
        return actual

    def uncertain(self, reservation: Reservation):
        if self.pending is None or reservation is not self.pending:
            raise ValueError("no matching active reservation")
        self.halted = True


def scenarios(input_tokens: int, output_tokens: int, investigations: int,
              paid_calls: int) -> dict:
    _positive_int(investigations, MAX_CASES)
    if type(paid_calls) is not int or not 0 <= paid_calls <= investigations:
        raise ValueError("paid calls must be within investigation count")
    _positive_int(input_tokens, MAX_TOKENS)
    _positive_int(output_tokens, MAX_TOKENS)
    rows = []
    for model, rate in RATES.items():
        per_call = rate.cost(input_tokens, output_tokens)
        rows.append({"model": model, "source": rate.source,
                     "per_paid_call_usd": usd(per_call),
                     "all_investigations_usd": usd(per_call * investigations),
                     "selective_paid_calls_usd": usd(per_call * paid_calls)})
    return {"scope": "illustrative_text_generation_only_not_total_cost_or_quality",
            "rate_date": RATE_DATE, "uncached_input_tokens": input_tokens,
            "billable_output_tokens_including_reasoning": output_tokens,
            "investigations": investigations, "paid_calls": paid_calls, "models": rows}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-tokens", type=int, required=True)
    parser.add_argument("--output-tokens", type=int, required=True)
    parser.add_argument("--investigations", type=int, required=True)
    parser.add_argument("--paid-calls", type=int, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(scenarios(args.input_tokens, args.output_tokens, args.investigations, args.paid_calls),
                     sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
