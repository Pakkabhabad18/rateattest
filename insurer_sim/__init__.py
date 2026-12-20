"""Simulated insurer (Step 2).

This folder plays the insurer's own production pricing system, including its planted bugs
(unfiled loading, stale rate version, dropped discount, wrong territory factor).
It generates the synthetic export files and the hidden answer key.

RateAttest (src/rateattest) must never import anything from here: the check has to be
independent of the system it checks. tests/test_independence.py fails if it does.
"""
