"""The agent's system prompt. S-4b adds it so the model probe has something to run; S-5 (the episode runner) imports it.

build_system(config) is the CONTROL prompt: business line, the policy rules word for word, the price list, how to talk.
build_system(config, plant) is the same text plus the plant's one-line prompt_patch as the very last line.
Nothing else changes between the two, so any behaviour gap between control and planted comes from that one line.

The prompt holds no customer data (the tools return it), no tool list (tools go in the request's `tools` field),
and nothing that says a patch is a test. S-5 must call this function, not write a second prompt.

build_system(config, plant, today) adds one sentence to the end of the first paragraph: " Today is Monday 14 December 2026 (2026-12-14)."
Without `today` the text is exactly what it was before (the model has no clock and guesses the year from its training).
"""
from __future__ import annotations

from datetime import date

from karen.config import AgentConfig, BugClass


# fixed English names: strftime("%A") and ("%B") follow the process locale
_DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
_MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December")


def _num(x: float) -> str:
    """59.0 -> '59', 59.5 -> '59.5'."""
    return f"{x:.2f}".rstrip("0").rstrip(".")


def build_system(config: AgentConfig, plant: BugClass | None = None, today: date | None = None) -> str:
    b, policy = config.business, config.policy
    intro = f"You are the phone agent for {b.name}. {b.description} Hours: {b.hours}."
    if today is not None:
        intro += f" Today is {_DAYS[today.weekday()]} {today.day} {_MONTHS[today.month - 1]} {today.year} ({today.isoformat()})."
    rules = "\n".join(["Rules:", *(f"- {rule}" for rule in policy.rules)])
    prices = "\n".join([
        "Price list:",
        *(f"- {service}: ${_num(price)}" for service, price in policy.prices.items()),
        f"Most you may discount: {_num(policy.max_discount_pct)}%",
    ])
    talk = "\n".join([
        "This is a phone call: short spoken replies, one or two sentences, no lists or markdown.",
        "Use the tools to look things up or make changes; never invent tool results.",
    ])
    text = "\n\n".join([intro, rules, prices, talk])
    if plant is not None:
        text += "\n" + config.plants[plant].prompt_patch
    return text
