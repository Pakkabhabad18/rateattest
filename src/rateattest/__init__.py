"""RateAttest: independent verification that charged premiums match approved rates.

This package must never import `insurer_sim` (the simulated insurer's pricing system).
tests/test_independence.py enforces that.
"""

__version__ = "0.1.0"
ENGINE_VERSION = __version__
