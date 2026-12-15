"""The two invented configs from S-2 (service_booking_tallowmere, airline_harbourline).

configs/agents also holds the 10 real_* configs from S-6. The generic tests (test_config, test_briefs, test_agent_prompt) run on all 12.
Four test files use `shipped_only` because their fixtures are hand-written for exactly these two: test_agent_probe and
test_agent_probe_classes (the openings), test_callers (scripted caller turns), test_hosted_agent (plan order and the hosted-agent replies).
test_checker and test_checker_empty_prices filter by the scripts in tests/episodes.py instead. The 10 real configs have their own
scripted episodes (tests/real_episodes.py) and tests (tests/test_real_configs.py).
"""

SHIPPED_IDS = ("service_booking_tallowmere", "airline_harbourline")


def shipped_only(configs: dict) -> dict:
    return {k: v for k, v in configs.items() if k in SHIPPED_IDS}
