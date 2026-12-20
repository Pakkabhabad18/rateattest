"""Write the approved source documents (the 'filings') as PDFs, from the insurer's filed values.

    uv run python -m insurer_sim.make_sources        # writes data/sources/*.pdf

These are what the AI Source Reader reads. They are produced from insurer_sim/production_config.py
(the correct, filed values), not from RateAttest's Rule Book, so the Source Reader's output can be
compared cell by cell with the hand-transcribed Rule Book to measure extraction accuracy.
"""

from __future__ import annotations

from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from fpdf import FPDF

from insurer_sim import production_config as cfg

OUT = Path("data/sources")
EFFECTIVE_TO = {1: date(2024, 1, 1), 2: date(2024, 8, 1), 3: None}


class Doc(FPDF):
    def __init__(self, title: str):
        super().__init__()
        self.doc_title = title
        self.set_auto_page_break(True, 18)

    def header(self):
        self.set_font("Helvetica", "I", 8)
        self.cell(0, 6, self.doc_title, align="L")
        self.cell(0, 6, f"Page {self.page_no()}", align="R", new_x="LMARGIN", new_y="NEXT")
        self.ln(2)

    def heading(self, text: str, size: int = 13):
        self.set_font("Helvetica", "B", size)
        self.multi_cell(0, 7, text, new_x="LMARGIN", new_y="NEXT")
        self.ln(1)

    def para(self, text: str):
        self.set_font("Helvetica", "", 10)
        self.multi_cell(0, 5.5, text, new_x="LMARGIN", new_y="NEXT")
        self.ln(2)

    def grid(self, header: list[str], rows: list[list[str]], widths: list[int] | None = None):
        self.set_font("Helvetica", "", 10)
        with self.table(col_widths=widths, text_align="CENTER") as t:
            r = t.row()
            for hcell in header:
                r.cell(hcell)
            for row in rows:
                r = t.row()
                for c in row:
                    r.cell(c)
        self.ln(3)


def _r(x: Decimal, unit: str) -> Decimal:
    return x.quantize(Decimal(unit), rounding=ROUND_HALF_UP)


def book_a() -> Path:
    pdf = Doc("Sample Life & General - Filed Rate Schedule - Loan-Linked Group Credit Cover")
    pdf.add_page()
    pdf.heading("Filed Rate Schedule: Loan-Linked Group Credit Cover", 15)
    pdf.para("Product code: A-LOAN. Jurisdiction: India (IN). Currency: INR (Rs).\n"
          "Effective from 1 April 2017 until replaced by a later filing.\n"
          "This schedule sets the single premium charged at the start of cover for borrowers of the "
          "partner bank and of the insurer's own branch and agency channels. The same rates apply in every "
          "sales channel. No loading, surcharge or channel adjustment may be applied unless it is filed.")
    pdf.para("Synthetic document produced for the RateAttest prototype (Flarre AI Innovation Challenge 2026). "
          "It is modelled on the structure of a filed rate schedule and is not a real insurer's filing.")
    pdf.add_page()
    pdf.heading("1. Rates")
    pdf.para("Table 1. Single premium rate per Rs 1,000 of sum insured (the loan amount), by loan type and loan "
          "tenure. Tenure bands are in months: 0-3y is 1 to 36 months, 3-5y is 37 to 60 months, 5-10y is "
          "61 to 120 months.")
    bands = [b[2] for b in cfg.LOAN_BANDS]
    pdf.grid(["Loan type", *[f"{b} ({lo}-{hi} m)" for lo, hi, b in cfg.LOAN_BANDS]],
              [[lt, *[str(cfg.LOAN_RATES_PER_1000[lt][b]) for b in bands]] for lt in cfg.LOAN_RATES_PER_1000])
    pdf.para("Premium = rate x sum insured / 1,000.")
    pdf.add_page()
    pdf.heading("2. Calculation rules")
    pdf.para(f"Section 3. Minimum premium. The premium shall not be less than Rs {cfg.LOAN_MIN_PREMIUM}.")
    pdf.para("Section 4. Rounding. The premium is rounded to the nearest rupee; an amount of exactly half a rupee "
          "is rounded up.")
    pdf.para("Section 5. Cancellation. If cover is cancelled, the premium retained is pro rata to the number of "
          "days of cover provided; the balance is refunded.")
    pdf.para("Order of calculation: tenure band, base rate x sum insured / 1,000, minimum premium, rounding.")
    pdf.heading("3. Worked example")
    ex = _r(Decimal(200000) * cfg.LOAN_RATES_PER_1000["gold"]["0-3y"] / 1000, "1")
    pdf.para(f"Gold loan of Rs 2,00,000 for 36 months: band 0-3y, rate 4.50. Premium = 4.50 x 200,000 / 1,000 "
          f"= Rs {ex}.")
    path = OUT / "bookA_filed_rate_schedule.pdf"
    pdf.output(str(path))
    return path


def book_b(version: int) -> Path:
    eff, base = cfg.MOTOR_VERSIONS[version]
    to = EFFECTIVE_TO[version]
    pdf = Doc(f"Sample Mutual - Private Passenger Auto Rate Manual - California - Version {version}")
    pdf.add_page()
    pdf.heading(f"Private Passenger Auto Rate Manual, Version {version}", 15)
    pdf.para(f"Product code: B-MOTOR. Jurisdiction: California (CA). Currency: USD.\n"
          f"Effective for policies with a term starting on or after {eff:%d %B %Y}"
          + (f" and before {to:%d %B %Y}." if to else ", until replaced.")
          + "\nRates are fixed for the policy term: a mid-term change is rated with the version in force at the "
            "start of the term.")
    if version == 3:
        pdf.para("This version applies the approved overall rate reduction of 28.8% to the Version 2 base rates.")
    pdf.para("Synthetic document produced for the RateAttest prototype (Flarre AI Innovation Challenge 2026).")
    pdf.add_page()
    pdf.heading("Rule 2. Base rates")
    pdf.para("Annual base premium by rating territory (USD).")
    pdf.grid(["Territory", "Base premium"], [[t, f"{r:.2f}"] for t, r in base.items()], [40, 40])
    pdf.add_page()
    pdf.heading("Rule 3. Driver age")
    pdf.para("Age of the principal driver at the start of the term. Multiply the base premium by the factor.")
    pdf.grid(["Age band", "Ages", "Factor"],
              [[b, f"{lo}-{hi}", str(cfg.MOTOR_AGE_FACTOR[b])] for lo, hi, b in cfg.MOTOR_AGE_BANDS], [40, 40, 40])
    pdf.add_page()
    pdf.heading("Rule 4. Insurance score")
    pdf.grid(["Score band", "Factor"], [[k, str(v)] for k, v in cfg.MOTOR_SCORE_FACTOR.items()], [40, 40])
    pdf.add_page()
    pdf.heading("Rules 6 to 8. Discounts")
    pdf.para("Discounts are applied one after another, in this order, to the premium after Rules 2 to 4.")
    names = {"MULTI_POLICY": "Rule 6. Multi-policy discount: the customer holds another policy with us "
                             "(multi_policy = Y).",
             "SAFE_DRIVER": "Rule 7. Claim-free discount: no claims in the last 3 years (claims_3y = 0).",
             "ONLINE": "Rule 8. Online purchase discount: the policy was bought online (sale_channel = online). "
                       "It is kept for the life of the policy, including after mid-term changes and at renewal."}
    pdf.grid(["Code", "Discount", "Condition"],
              [[c, f"{int(p * 100)}%", f"{a} = {v}"] for c, a, v, p in cfg.MOTOR_DISCOUNTS], [45, 30, 60])
    for c, *_ in cfg.MOTOR_DISCOUNTS:
        pdf.para(names[c])
    pdf.add_page()
    pdf.heading("Rules 9 to 11")
    pdf.para("Rule 9. Schedule rating. On a risk referred to an underwriter (uw_referral = Y), the underwriter may "
          "apply a factor between 0.90 and 1.10, after the discounts and before the minimum premium. The referral "
          "must be recorded.")
    pdf.para(f"Rule 10. Minimum premium. The annual premium shall not be less than USD {cfg.MOTOR_MIN_PREMIUM}.")
    pdf.para("Rule 11. Rounding. Round the final premium to the nearest cent, half up.")
    pdf.para("Order of calculation: base premium (Rule 2), driver age factor (Rule 3), insurance score factor "
          "(Rule 4), discounts (Rules 6, 7, 8 in order), schedule rating if any (Rule 9), minimum premium "
          "(Rule 10), rounding (Rule 11).")
    pdf.add_page()
    pdf.heading("Worked example")
    p = base["T3"] * cfg.MOTOR_AGE_FACTOR["40-64"] * cfg.MOTOR_SCORE_FACTOR["A"] * Decimal("0.90") * Decimal("0.85") * Decimal("0.88")
    final = _r(max(p, cfg.MOTOR_MIN_PREMIUM), "0.01")
    pdf.para(f"Territory T3, driver aged 45, score band A, multi-policy Y, no claims in 3 years, bought online: "
          f"{base['T3']:.2f} x 0.92 x 0.85 x 0.90 x 0.85 x 0.88 = {p.quantize(Decimal('0.0001'))}; "
          f"after the minimum premium and rounding, USD {final}.")
    path = OUT / f"bookB_rate_manual_v{version}.pdf"
    pdf.output(str(path))
    return path


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for path in [book_a(), book_b(1), book_b(2), book_b(3)]:
        print("wrote", path)


if __name__ == "__main__":
    main()
