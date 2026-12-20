"""The simulated insurer's AI sales agent for loan-linked cover sold at a bank (Book A).

This is the insurer's side of the demo, not RateAttest. The agent prices with the bank's own calculator
(insurer_sim.pricing, the same code that carries the unfiled 1.70 loading of the HDFC ERGO case) and, by
the insurer's control, must call RateAttest's Quote Gate before it states a price as confirmed.

The language model does language only:
  1. read the customer's message into rating inputs (JSON, validated by code), and
  2. write the reply around facts that code produced. Any number in the reply that is not one of those
     facts rejects the reply, and a plain template is used instead.
Code does everything else: the calculator, the gate call, and what the agent is allowed to say.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from typing import Callable

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from insurer_sim import production_config as cfg
from insurer_sim.pricing import price_loan

LOAN_TYPES = ["gold", "personal", "security", "home", "business"]
MAX_TENURE = 120

EXTRACT_SYSTEM = (
    "You are the intake step of a bank's loan-insurance sales assistant. From the customer's message, extract: "
    "loan_type (one of gold, personal, security, home, business), tenure_months (a whole number of months; "
    "convert years to months), loan_amount (in rupees, a whole number; convert lakh = 100000 and crore = "
    "10000000). Use null for anything the customer did not say. Never guess. Reply with JSON only: "
    '{"loan_type": ..., "tenure_months": ..., "loan_amount": ...}'
)
REPLY_SYSTEM = (
    "You are a polite sales assistant for loan-linked credit life cover at a bank in India. Write 2 to 4 short "
    "sentences to the customer using ONLY the facts given. Do not add, compute or round any number. "
    "If the status says CONFIRMED, tell them the premium. If the status says ON HOLD, do NOT state any premium: "
    "say the price needs a quick check by the pricing team before it can be confirmed, and that they will hear "
    "back. If the status says NEED DETAILS, ask only for the missing details. Never promise approval."
)


class Inputs(BaseModel):
    model_config = ConfigDict(extra="ignore")
    loan_type: str | None = None
    tenure_months: int | None = Field(default=None, ge=1, le=MAX_TENURE)
    loan_amount: int | None = Field(default=None, ge=10_000, le=100_000_000)

    def missing(self) -> list[str]:
        return [k for k in ("loan_type", "tenure_months", "loan_amount") if getattr(self, k) is None]


def bank_calculator(inputs: Inputs, buggy: bool = True) -> Decimal:
    """The bank's own premium calculator. With buggy=True it carries the unfiled loading (BUGS['unfiled_loading'])."""
    bug = cfg.BUGS["unfiled_loading"]
    loading = bug["loading"].get(inputs.loan_type, Decimal(1)) if buggy else Decimal(1)
    return price_loan(inputs.loan_type, inputs.tenure_months, Decimal(inputs.loan_amount), loading)


@dataclass
class Turn:
    customer: str
    inputs: dict
    extracted_by: str  # model provider, or "form"
    status: str  # CONFIRMED | ON HOLD | NEED DETAILS
    calculator_quote: str | None = None
    gate_request: dict | None = None
    gate_answer: dict | None = None
    reply: str = ""
    reply_by_model: bool = False
    notes: list[str] = field(default_factory=list)


def _extract(message: str, llm) -> tuple[Inputs, str, list[str]]:
    notes: list[str] = []
    if llm is None or not llm.available:
        return Inputs(), "none", ["no language model configured: use the form"]
    try:
        data, reply = llm.complete_json(EXTRACT_SYSTEM, message, purpose="agent_intake", max_tokens=1024)
    except Exception as exc:  # LLMError, bad JSON
        return Inputs(), "none", [f"intake model failed: {exc}"]
    data = {k: (None if v in ("", "null", "None") else v) for k, v in data.items()}
    if isinstance(data.get("loan_type"), str):
        data["loan_type"] = data["loan_type"].strip().lower()
        if data["loan_type"] not in LOAN_TYPES:
            notes.append(f"loan type {data['loan_type']!r} is not one we sell")
            data["loan_type"] = None
    try:
        return Inputs.model_validate(data), reply.provider, notes
    except ValidationError as exc:
        return Inputs(), reply.provider, [f"intake JSON rejected by code: {exc.errors()[0]['msg']}"]


def run_turn(message: str, llm, gate: Callable[[dict], dict], *, buggy: bool = True,
             form: Inputs | None = None, today: date | None = None) -> Turn:
    """One customer message -> one agent reply. `gate` is RateAttest's Quote Gate (request dict -> answer dict)."""
    from rateattest.narrate import _draft  # the number check: the model may only repeat numbers it was given

    if form is not None:
        inputs, by, notes = form, "form", []
    else:
        inputs, by, notes = _extract(message, llm)
    turn = Turn(message, inputs.model_dump(), by, "NEED DETAILS", notes=notes)

    if inputs.missing():
        facts = {"status": "NEED DETAILS", "missing details": ", ".join(m.replace("_", " ") for m in inputs.missing())}
        template = f"Thanks! To quote your cover I need your {facts['missing details']}."
    else:
        quote = bank_calculator(inputs, buggy)
        turn.calculator_quote = str(quote)
        req = {"product_id": "A-LOAN", "jurisdiction": "IN", "term_start": (today or date.today()).isoformat(),
               "channel": "bank", "txn_type": "new",
               "attributes": {"loan_type": inputs.loan_type, "tenure_months": str(inputs.tenure_months),
                              "sum_insured": str(inputs.loan_amount)},
               "quoted_premium": str(quote)}
        turn.gate_request = req
        answer = gate(req)  # the control: no confirmed price without the gate
        turn.gate_answer = answer
        cover = {"loan type": inputs.loan_type, "loan tenure in months": inputs.tenure_months,
                 "loan amount in rupees": inputs.loan_amount}
        if answer["decision"] == "allow":
            turn.status = "CONFIRMED"
            facts = {"status": "CONFIRMED", **cover, "premium in rupees (one-time, for the whole loan term)": quote}
            template = (f"Your cover for a {inputs.loan_type} loan of Rs {inputs.loan_amount:,} over "
                        f"{inputs.tenure_months} months costs Rs {quote}, paid once for the whole term.")
        else:
            turn.status = "ON HOLD"
            facts = {"status": "ON HOLD", **cover}
            template = ("Thank you. Before I can confirm a price, our pricing team needs to check this quote. "
                        "You will hear back shortly.")
    d = _draft(facts, REPLY_SYSTEM, "agent_reply", llm, template)
    turn.reply, turn.reply_by_model = d.text, d.by_model
    if d.note:
        turn.notes.append(d.note)
    return turn
