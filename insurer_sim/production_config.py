"""The simulated insurer's own production rating configuration.

Written separately from the Rule Book (data/rulebook/*.json), in a different format, the way a
real insurer's system is configured separately from its filings. tests/test_synthetic_data.py
checks that the correct parts of this config match the filed rules.

The planted bugs live in BUGS. RateAttest never reads this file.
"""

from datetime import date
from decimal import Decimal as D

# ---------------- Book A: loan-linked cover, India ----------------
LOAN_BANDS = [(1, 36, "0-3y"), (37, 60, "3-5y"), (61, 120, "5-10y")]
LOAN_RATES_PER_1000 = {
    "gold":     {"0-3y": D("4.50"), "3-5y": D("6.25"), "5-10y": D("9.80")},
    "personal": {"0-3y": D("5.10"), "3-5y": D("7.00"), "5-10y": D("11.20")},
    "security": {"0-3y": D("3.20"), "3-5y": D("4.10"), "5-10y": D("6.60")},
    "home":     {"0-3y": D("2.40"), "3-5y": D("3.30"), "5-10y": D("5.10")},
    "business": {"0-3y": D("4.80"), "3-5y": D("6.60"), "5-10y": D("10.40")},
}
LOAN_MIN_PREMIUM = D("250")
LOAN_ROUND = D("1")

# ---------------- Book B: personal motor, California-style ----------------
# version -> (effective_from, territory base rates). Version 0 = legacy 2022 rates (no filing loaded).
MOTOR_VERSIONS = {
    0: (date(2022, 1, 1), {"T1": D("795.40"), "T2": D("911.80"), "T3": D("1067.00"), "T4": D("1222.20"), "T5": D("1435.60")}),
    1: (date(2023, 1, 1), {"T1": D("820.00"), "T2": D("940.00"), "T3": D("1100.00"), "T4": D("1260.00"), "T5": D("1480.00")}),
    2: (date(2024, 1, 1), {"T1": D("869.20"), "T2": D("996.40"), "T3": D("1166.00"), "T4": D("1335.60"), "T5": D("1568.80")}),
    3: (date(2024, 8, 1), {"T1": D("618.87"), "T2": D("709.44"), "T3": D("830.19"), "T4": D("950.95"), "T5": D("1116.99")}),
}
MOTOR_AGE_BANDS = [(18, 24, "18-24"), (25, 39, "25-39"), (40, 64, "40-64"), (65, 99, "65+")]
MOTOR_AGE_FACTOR = {"18-24": D("1.85"), "25-39": D("1.00"), "40-64": D("0.92"), "65+": D("1.15")}
MOTOR_SCORE_FACTOR = {"A": D("0.85"), "B": D("1.00"), "C": D("1.20"), "D": D("1.45")}
MOTOR_DISCOUNTS = [  # applied in this order
    ("MULTI_POLICY", "multi_policy", "Y", D("0.10")),
    ("SAFE_DRIVER", "claims_3y", "0", D("0.15")),
    ("ONLINE", "sale_channel", "online", D("0.12")),
]
MOTOR_MIN_PREMIUM = D("450.00")
MOTOR_ROUND = D("0.01")

# ---------------- Planted bugs (the hidden truth) ----------------
BUGS = {
    # 1. HDFC ERGO style: unfiled loading on bank-channel loan covers
    "unfiled_loading": {
        "channel": "bank",
        "loading": {"gold": D("1.70"), "personal": D("1.70"), "security": D("1.20")},
        "fixed_from": date(2025, 10, 1),  # gold/personal fixed then; security NOT fixed (scenario 11)
        "still_broken_after_fix": {"security"},
    },
    # 2. Auto & General style: ONLINE discount dropped on mid-term changes after a system release
    "discount_dropped": {"from": date(2024, 3, 1), "discount": "ONLINE"},
    # 3. Sompo style: v3 rate cut (effective 2024-08-01) not applied; v2 used until a late fix
    "stale_version": {"from": date(2024, 8, 1), "until": date(2024, 12, 1), "used_version": 2},
    # 4. Occidental style: data load maps territory T3 to T4's base rate for a period
    "wrong_factor": {"territory": "T3", "priced_as": "T4", "from": date(2025, 1, 15), "until": date(2025, 7, 1)},
}
