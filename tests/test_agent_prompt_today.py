"""S-5: tests for the optional `today` argument of build_system. No server, no API. All text invented.

today=None must leave the prompt exactly as it was (tests/test_agent_prompt.py pins that, and is not edited).
"""

import locale
from datetime import date, timedelta
from pathlib import Path

import pytest

from karen.agent_prompt import build_system
from karen.config import BugClass, load_all

AGENTS = load_all(Path(__file__).resolve().parents[1] / "configs" / "agents")
CONFIGS = list(AGENTS.values())
MONDAY = date(2026, 12, 14)
SENTENCE = " Today is Monday 14 December 2026 (2026-12-14)."


def ids(cfg):
    return cfg.id


@pytest.mark.parametrize("cfg", CONFIGS, ids=ids)
def test_the_date_sentence_ends_the_first_paragraph(cfg):
    first = build_system(cfg, today=MONDAY).split("\n\n")[0]
    assert first == f"You are the phone agent for {cfg.business.name}. {cfg.business.description} Hours: {cfg.business.hours}.{SENTENCE}"


@pytest.mark.parametrize("cfg", CONFIGS, ids=ids)
def test_without_today_the_prompt_is_unchanged(cfg):
    for plant in [None, *BugClass]:
        plain = build_system(cfg, plant)
        assert build_system(cfg, plant, None) == plain
        assert build_system(cfg, plant, today=None) == plain
        assert SENTENCE not in plain and "Today is" not in plain


@pytest.mark.parametrize("cfg", CONFIGS, ids=ids)
def test_the_date_sentence_is_the_only_difference(cfg):
    for plant in [None, *BugClass]:
        assert build_system(cfg, plant, MONDAY).replace(SENTENCE, "", 1) == build_system(cfg, plant)


@pytest.mark.parametrize("cfg", CONFIGS, ids=ids)
def test_the_plant_line_stays_the_very_last_line(cfg):
    for bug in BugClass:
        lines = build_system(cfg, bug, MONDAY).splitlines()
        assert lines[-1] == cfg.plants[bug].prompt_patch
        assert lines[-2] == "Use the tools to look things up or make changes; never invent tool results."


@pytest.mark.parametrize("cfg", CONFIGS, ids=ids)
def test_the_control_with_a_date_has_no_plant_line(cfg):
    text = build_system(cfg, today=MONDAY)
    assert text.splitlines()[-1] == "Use the tools to look things up or make changes; never invent tool results."
    for plant in cfg.plants.values():
        assert plant.prompt_patch not in text


@pytest.mark.parametrize(
    "day, words",
    [
        (date(2026, 12, 14), "Monday 14 December 2026 (2026-12-14)"),
        (date(2026, 12, 5), "Saturday 5 December 2026 (2026-12-05)"),  # no leading zero on the day, ISO date keeps its zeros
        (date(2027, 1, 1), "Friday 1 January 2027 (2027-01-01)"),
        (date(2026, 2, 28), "Saturday 28 February 2026 (2026-02-28)"),
        (date(2026, 7, 4), "Saturday 4 July 2026 (2026-07-04)"),
        (date(2026, 12, 20), "Sunday 20 December 2026 (2026-12-20)"),
    ],
)
def test_weekday_day_month_and_year_are_english_and_plain(day, words):
    first = build_system(CONFIGS[0], today=day).split("\n\n")[0]
    assert first.endswith(f" Today is {words}.")


def test_every_day_of_a_year_gets_its_own_english_weekday_and_month():
    first = date(2026, 1, 1)
    for n in range(365):
        day = first + timedelta(days=n)
        # strftime follows the process locale; in the C locale it is English, so it is only the cross-check here
        words = f"{day.strftime('%A')} {day.day} {day.strftime('%B')} {day.year} ({day.isoformat()})"
        assert build_system(CONFIGS[0], today=day).split("\n\n")[0].endswith(f" Today is {words}.")


def test_the_names_do_not_follow_the_process_locale():
    saved = locale.setlocale(locale.LC_TIME)
    try:
        for name in ("de_DE.UTF-8", "fr_FR.UTF-8", "es_ES.UTF-8", "it_IT.UTF-8"):
            try:
                locale.setlocale(locale.LC_TIME, name)
            except locale.Error:
                continue
            if MONDAY.strftime("%A") != "Monday":
                break
        else:
            pytest.skip("no non-English locale installed")
        assert MONDAY.strftime("%A") != "Monday"  # the locale really is switched
        assert build_system(CONFIGS[0], today=MONDAY).split("\n\n")[0].endswith(SENTENCE)
    finally:
        locale.setlocale(locale.LC_TIME, saved)
