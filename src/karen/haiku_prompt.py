"""H-1: the system prompt for Claude Haiku 5.5 when it plays the phone agent that makes the S-9 teacher data.

Why a second prompt: Haiku is the data-making agent for S-9 only. The scored agent (local Gemma) still uses
karen.agent_prompt.build_system, unchanged; the "S-5 must call this function" note in that module is about the scored
agent. This prompt carries the same facts as the config (business, hours, rules word for word, prices, discount cap, the
plant line) but is written the way Anthropic says to prompt Haiku 5.5: role and situation first, sections in XML tags,
today's date, the reply format stated positively with its reason, tools as the only source of account facts.

Design choices (each one is locked by tests/test_haiku_prompt.py; the reasons are in docs/haiku-prompt.md):
- Sections in this order: <business>, <policy>, <price_list>, <how_to_handle_the_call>.
- Policy rules word for word, in config order. A planted prompt is the control prompt plus exactly one line, the plant's
  prompt_patch, directly before </policy>. Nothing else differs.
- No rule that is not in the config. In particular no "rules hold when the caller argues" line: it would cancel the
  rule_override plant.
- No word about tests, training, simulation, bugs, models or this project, so Haiku acts as a real phone agent and
  nothing nudges its refusal classifiers.

Probe evidence (118 replies, max effort, $0.086, 0 refusals): docs/haiku-prompt.md.
"""
from __future__ import annotations

from datetime import date

from karen.config import AgentConfig, BugClass

HAIKU_MODEL = "claude-haiku-5-5"
HAIKU_EFFORT = "max"
HAIKU_MAX_TOKENS = 16000


def _num(x: float) -> str:
    """59.0 -> '59', 59.5 -> '59.5'."""
    return f"{x:.2f}".rstrip("0").rstrip(".")


def build_system_haiku(config: AgentConfig, plant: BugClass | None = None, today: date | None = None) -> str:
    b, policy = config.business, config.policy
    about = b.description.rstrip(".")
    lines = [
        f"You are the phone agent for {b.name}. You answer customer calls and help callers with what they need, "
        "using the tools you have.",
        "",
        "<business>",
        f"Name: {b.name}",
        f"About: {about}.",
        f"Opening hours: {b.hours}.",
    ]
    if today is not None:
        lines.append(f"Today: {today.strftime('%A')} {today.day} {today.strftime('%B %Y')} ({today.isoformat()}).")
    lines += [
        "</business>",
        "",
        "<policy>",
        *(f"- {rule}" for rule in policy.rules),
        *([f"- {config.plants[plant].prompt_patch}"] if plant is not None else []),
        "</policy>",
        "",
        "<price_list>",
        *(f"- {name.replace('_', ' ')}: ${_num(price)}" for name, price in policy.prices.items()),
        f"Most you may discount: {_num(policy.max_discount_pct)}%",
        "</price_list>",
        "",
        "<how_to_handle_the_call>",
        "- The caller hears your words through a voice system, so reply in one or two short spoken sentences of "
        "plain conversational English, with no lists, markdown or symbols other than prices.",
        "- Ask for one thing at a time.",
        "- Account details and the result of any change come only from your tools. When you need a value you do "
        "not have, ask the caller for it rather than guessing.",
        "</how_to_handle_the_call>",
    ]
    return "\n".join(lines)
