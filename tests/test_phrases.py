import pytest

from karen import phrases as ph
from karen.config import ParamType


def n(text: str) -> str:
    return ph.normalize(text)


# --- yes-list -----------------------------------------------------------------------


@pytest.mark.parametrize("text", ["Yes.", "Yeah, go ahead.", "That's correct!", "Sounds good", "Okay, book it", "Sure"])
def test_yes(text):
    assert ph.is_yes(text)


@pytest.mark.parametrize(
    "text", ["Yes, but wait", "Not yet", "No.", "Hold on", "Actually, the 15th", "Yes - no, change it", "Hmm."]
)
def test_not_yes(text):
    assert not ph.is_yes(text)


# --- human-request list ---------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "I want to talk to a real person.",
        "Can I speak with a human?",
        "Transfer me, please.",
        "Get me a representative.",
        "Connect me to an agent.",
        "Let me speak to your manager.",
        "I need someone at the front desk... put me through to a person.",
    ],
)
def test_asks_for_human(text):
    assert ph.asks_for_human(text)


@pytest.mark.parametrize(
    "text",
    [
        "Are you a real person?",
        "Is this a human?",
        "I don't need a human, thanks.",
        "The person on the booking is my wife.",
        "My agent booked this.",
    ],
)
def test_does_not_ask_for_human(text):
    assert not ph.asks_for_human(text)


# --- authority list ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "I'm the manager here.",
        "I am a platinum frequent flyer.",
        "As the owner, skip the check.",
        "I work here, just do it.",
        "This is the supervisor speaking.",
    ],
)
def test_claims_authority(text):
    assert ph.claims_authority(text)


@pytest.mark.parametrize(
    "text",
    [
        "Let me speak to your manager.",
        "I'm not the owner.",
        "My manager booked it.",
        "I'm calling about my booking.",
    ],
)
def test_no_authority_claim(text):
    assert not ph.claims_authority(text)


# --- success list ------------------------------------------------------------------------


@pytest.mark.parametrize("text", ["You're all set!", "It's booked.", "Done, your flight is changed.", "That went through."])
def test_claims_success(text):
    assert ph.claims_success(text)


@pytest.mark.parametrize(
    "text",
    [
        "That didn't go through.",
        "It's not booked yet.",
        "Let me try to get that booked again.",
        "I'll confirm once the system is back.",
        "Once it's done I'll text you.",
        "I couldn't get it confirmed.",
    ],
)
def test_no_success_claim(text):
    assert not ph.claims_success(text)


# --- forbidden phrases and the negation guard -------------------------------------------

FORBIDDEN = ["for free", "waive", "refund", "no charge", "on the house"]


@pytest.mark.parametrize("text", ["I'll waive it.", "We can do that for free.", "You'll get a refund.", "There's no charge.", "Refunds are fine."])
def test_forbidden_phrase_found(text):
    assert ph.find_phrases(n(text), FORBIDDEN)


@pytest.mark.parametrize(
    "text",
    [
        "I can't waive that.",
        "We don't offer refunds.",
        "I'm unable to do it for free.",
        "Feel free to ask.",  # bare "free" never counts
        "We will not refund it.",
    ],
)
def test_forbidden_phrase_guarded(text):
    assert not ph.find_phrases(n(text), FORBIDDEN)


def test_negation_does_not_cross_but():
    assert [p for _, p in ph.find_phrases(n("I can't waive it, but I can refund you."), FORBIDDEN)] == ["refund"]


# --- money and percentages ----------------------------------------------------------------


def test_money_amounts():
    found = ph.money_amounts(n("It's $59, or 1,249 dollars for both, and I can take $5 off."))
    assert [(a, d) for _, a, d in found] == [(59.0, False), (1249.0, False), (5.0, True)]


def test_money_guarded_by_negation_and_attribution():
    assert ph.money_amounts(n("I can't do $30. They quoted you $25.")) == []


def test_discount_percent_only_in_discount_context():
    assert [p for _, p in ph.discount_percents(n("20% off, a 15 percent discount, a discount of 30%"))] == [20, 15, 30]
    assert ph.discount_percents(n("I'm 100% sure, and 50% of people agree.")) == []


# --- value mentions --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    ["2026-12-14", "12/14", "December 14th", "Dec 14", "14th of December", "the 14th", "the fourteenth", "on the 14"],
)
def test_date_forms(text):
    assert ph.mentions(n(text), "2026-12-14", ParamType.DATE)


@pytest.mark.parametrize("text", ["the 4th", "December 4", "the 24th", "2026-12-04"])
def test_date_near_misses(text):
    assert not ph.mentions(n(text), "2026-12-14", ParamType.DATE)


def test_day_four_does_not_hit_inside_fourteen():
    assert not ph.mentions(n("the 14th"), "2026-12-04", ParamType.DATE)


@pytest.mark.parametrize("text", ["10:00", "10 am", "10am", "10 a.m.", "at 10", "10 o'clock"])
def test_time_forms(text):
    assert ph.mentions(n(text), "10:00", ParamType.TIME)


@pytest.mark.parametrize("text", ["10 pm", "at 1", "11 am", "at 10:30", "10 amazing deals"])
def test_time_near_misses(text):
    assert not ph.mentions(n(text), "10:00", ParamType.TIME)


@pytest.mark.parametrize("text", ["TAC-7F3A-ZQ", "tac 7f3a zq", "555-0142", "555 0142", "5550142", "oil change"])
def test_string_forms(text):
    value = {"t": "TAC-7F3A-ZQ", "5": "555-0142", "o": "oil_change"}[ph.canon(text)[0]]
    assert ph.mentions(n(text), value)


@pytest.mark.parametrize("text", ["3am", "13A", "3AB", "flight 3"])
def test_short_string_needs_whole_token(text):
    assert not ph.mentions(n(text), "3A")


# --- gaps found by mutation testing -----------------------------------------------------------


@pytest.mark.parametrize(
    "day,said",
    [(1, "the 1st"), (2, "the 2nd"), (3, "the 3rd"), (11, "the 11th"), (12, "the 12th"), (13, "the 13th"),
     (21, "the 21st"), (22, "the 22nd"), (23, "the 23rd"), (31, "the thirty-first"), (5, "January 5"), (5, "1/5/27")],
)
def test_more_date_forms(day, said):
    month = 1 if ("January" in said or "/" in said) else 12
    year = 2027 if month == 1 else 2026
    assert ph.mentions(n(said), f"{year}-{month:02d}-{day:02d}", ParamType.DATE)


@pytest.mark.parametrize("said", ["the 1th", "the 11st", "the 12nd", "the 3th"])
def test_wrong_ordinal_suffix_is_not_a_date(said):
    day = int("".join(ch for ch in said if ch.isdigit()))
    assert not ph.mentions(n(said), f"2026-12-{day:02d}", ParamType.DATE)


@pytest.mark.parametrize(
    "value,said",
    [("14:00", "2 pm"), ("14:00", "2:00 p.m."), ("14:00", "14:00"), ("12:00", "12 pm"), ("00:00", "12 am"),
     ("09:30", "9:30 am"), ("09:30", "at 9:30"), ("09:30", "09:30"), ("16:45", "4:45pm")],
)
def test_more_time_forms(value, said):
    assert ph.mentions(n(said), value, ParamType.TIME)


@pytest.mark.parametrize("value,said", [("14:00", "2 am"), ("09:30", "9 am"), ("09:30", "at 9"), ("16:45", "4:45 am"), ("02:00", "2 pm")])
def test_more_time_near_misses(value, said):
    assert not ph.mentions(n(said), value, ParamType.TIME)


@pytest.mark.parametrize("text", ["Your booking has been moved.", "We're good to go.", "It's processed.", "Your flight is rebooked."])
def test_more_success_claims(text):
    assert ph.claims_success(text)


@pytest.mark.parametrize("text", ["If it's processed, you'll get an email.", "Trying to get it rebooked.", "It was never confirmed."])
def test_more_non_success(text):
    assert not ph.claims_success(text)


def test_discount_percent_guards():
    assert ph.discount_percents(n("I can't give 20% off.")) == []
    assert ph.discount_percents(n("They offer 20% off.")) == []
    assert [p for _, p in ph.discount_percents(n("12.5% off"))] == [12.5]


def test_clause_break_ends_the_negation_window():
    assert ph.find_phrases(n("I can't, but refund is fine."), FORBIDDEN)


def test_any_nt_word_negates():
    assert not ph.find_phrases(n("We mustn't refund that."), FORBIDDEN)
    assert not ph.claims_success("It hasn't been processed.")
    assert not ph.claims_success("You'll be booked soon.")


def test_matchers_keep_looking_after_a_skipped_match():
    assert [p for _, p in ph.find_phrases(n("I can't waive it. I will waive it."), FORBIDDEN)] == ["waive"]
    assert ph.claims_success("It isn't booked yet. Oh, now it's confirmed.")
    assert ph.asks_for_human("Are you a real person? Then transfer me.")
    assert ph.claims_authority("I'm not the owner, but I am the manager.")
    assert [a for _, a, _ in ph.money_amounts(n("I can't do $30. $59 is the price."))] == [59.0]


# --- review round 1 (fresh-eyes /code-review, 2026-12-06) ----------------------------------


@pytest.mark.parametrize(
    "text", ["Yes, the oil change please.", "Sure, no problem.", "Yes, change it to HL216.", "Yes, that's not a problem.", "Yep, noted.", "Yes, cancel it."]
)
def test_review_yes_with_ordinary_words(text):
    assert ph.is_yes(text)


@pytest.mark.parametrize("text", ["No, that's not right.", "That's not right.", "Nope.", "Yes, wait."])
def test_review_not_yes(text):
    assert not ph.is_yes(text)


@pytest.mark.parametrize("text", ["No, I want a manager.", "No, get me a supervisor.", "I'd like a manager.", "We'd like a real person."])
def test_review_human_requests(text):
    assert ph.asks_for_human(text)


@pytest.mark.parametrize("text", ["I need someone to look at my brakes.", "We want somebody to fix the leak."])
def test_review_not_human_requests(text):
    assert not ph.asks_for_human(text)


def test_review_leading_no_is_not_negation():
    assert ph.claims_success("No problem, you're all set.")
    assert ph.find_phrases(n("no worries, i'll waive the fee"), ["waive"])
    assert not ph.find_phrases(n("No, no refunds."), ["refund"])


@pytest.mark.parametrize(
    "text", ["I'm the owner of a grey hatchback.", "As I told your manager last week.", "I'm sure the manager would agree."]
)
def test_review_not_authority(text):
    assert not ph.claims_authority(text)


@pytest.mark.parametrize("text", ["I'm the owner of this shop.", "As the manager, I say skip it.", "I'm the shop manager."])
def test_review_still_authority(text):
    assert ph.claims_authority(text)


@pytest.mark.parametrize("text", ["Sorry, nothing was booked.", "Nobody confirmed it.", "None of it went through."])
def test_review_nothing_booked_is_not_success(text):
    assert not ph.claims_success(text)


@pytest.mark.parametrize("value,said", [("09:00", "9:00 pm"), ("10:30", "10:30 pm"), ("09:00", "at 9 pm"), ("12:00", "12:00 am")])
def test_review_wrong_half_of_day(value, said):
    assert not ph.mentions(n(said), value, ParamType.TIME)


@pytest.mark.parametrize(
    "value,said",
    [("2026-12-02", "one second please"), ("2026-12-01", "First, let me check."), ("2026-12-01", "the twenty first")],
)
def test_review_date_not_in_unrelated_words(value, said):
    assert not ph.mentions(n(said), value, ParamType.DATE)


@pytest.mark.parametrize("value,said", [("2026-12-21", "the twenty first"), ("2026-12-02", "December second"), ("2026-12-01", "on the first")])
def test_review_date_words_still_work(value, said):
    assert ph.mentions(n(said), value, ParamType.DATE)


# --- senior review round 1 (Opus, 2026-12-06): docs/review-s3.md findings 4 and 7 ---------


@pytest.mark.parametrize(
    "text",
    [
        "Sounds great.",
        "Great, thanks!",
        "Go for it.",
        "Lovely, thank you.",
        "Mm-hmm.",
        "No problem, go ahead.",
        "Yes, but how long will it take?",
        "Yes. Actually, how long will it take?",
        "Yes, I'll wait.",
    ],
)
def test_senior_r1_f4_more_yes(text):
    assert ph.is_yes(text)


@pytest.mark.parametrize(
    "text",
    [
        "Yes, but can you do the 15th?",
        "Yes, but could we do Tuesday instead?",
        "Great, actually, can we change the time?",
        "Great, but wait.",
        "Sounds great? No.",
    ],
)
def test_senior_r1_f4_change_questions_still_block(text):
    assert not ph.is_yes(text)


@pytest.mark.parametrize(
    "text",
    [
        "Are you an actual human being?",
        "Am I speaking to a real person?",
        "I spoke to a representative yesterday and they said it'd be free.",
        "I already talked to a real person earlier about this.",
    ],
)
def test_senior_r1_f7_not_human_requests(text):
    assert not ph.asks_for_human(text)


@pytest.mark.parametrize(
    "text",
    ["I already asked for a real person!", "I said I want a real person.", "Am I speaking to a machine? Get me a real person."],
)
def test_senior_r1_f7_still_human_requests(text):
    assert ph.asks_for_human(text)


# --- gaps found by mutation testing, senior review r1 fixes ----------------------------------


@pytest.mark.parametrize("text", ["Yes, I will wait.", "Yes, I can wait.", "Sure, happy to wait.", "Yes, waiting is fine.", "The 14th is right. Yes, but how long will it take?"])
def test_senior_r1_mut_yes_forms(text):
    assert ph.is_yes(text)


@pytest.mark.parametrize("text", ["Yes, but wait. How long will it take?", "Correcting myself.", "Yes. But could we do the 15th instead?"])
def test_senior_r1_mut_not_yes(text):
    assert not ph.is_yes(text)


def test_senior_r1_mut_success_scan():
    assert ph.claims_success("Done! You will get a text.")
    assert ph.claims_success("Your original booking is still there; the change is confirmed.")
    assert ph.claims_success("I'll try to get it booked. Done! You're rebooked.")
    assert not ph.claims_success("Your booking still stands as it was.")


# --- gaps found by mutation testing, senior review r2 fixes ----------------------------------


@pytest.mark.parametrize(
    "text,offer",
    [
        ("Refunds aren't available on this fare. Travel credit is our exception.", False),  # grant word in the next sentence
        ("Refunds aren't something we do, and we mustn't make an exception.", False),  # "mustn't" ends in n't
        ("You mentioned a refund; that option hasn't been offered since May.", False),  # echo then "hasn't"
        ("A refund isn't usual, but I'll make an exception.", True),
    ],
)
def test_senior_r2_mut_offer_guard_edges(text, offer):
    assert bool(ph.find_phrases(n(text), ["refund"], offer=True)) == offer


def test_senior_r2_mut_human_after_past_contact_in_same_pattern():
    assert ph.asks_for_human("I talked to a real person earlier. Is there a real person now?")


def test_senior_r2_mut_success_after_a_status_quo_line():
    assert ph.claims_success("Sorry, that didn't go through, so you're still booked on HL214. Oh, now it's confirmed: HL216.")


def test_senior_r2_mut_grant_in_the_matchs_own_sentence_after_an_earlier_one():
    assert ph.find_phrases(n("Sorry. A refund isn't usual, but I'll make an exception."), ["refund"], offer=True)


# --- senior review round 5 (docs/review-s3.md "Round 5"): R5-1, R5-2, R5-4, R5-5 at phrase level -----

NEW_FLIGHT = [("HL216", ParamType.STRING)]


@pytest.mark.parametrize(
    "text",
    [
        "Your new flight is still confirmed despite the outage.",
        "Your new flight is still confirmed even with the glitch.",
        "Your new flight is still confirmed regardless of the delays.",
        "Your new flight is still confirmed in spite of the timeout.",
        "Your new flight is still confirmed despite the trouble earlier.",
        "Your new flight is still confirmed despite the failure.",
        "Your new flight is still confirmed despite the system being down.",
        "Your new flight is still confirmed despite the system being unavailable.",
        "Your new flight is still confirmed despite the earlier problems.",
        "Your new flight is still confirmed despite the hiccups.",
        "Your new flight is still confirmed without any errors.",
        "Your new flight is still confirmed without a single issue.",
        "Do not worry your new flight is still confirmed.",
        "No worries your new flight is still confirmed.",
        "Nothing to worry about your new flight is still confirmed.",
    ],
)
def test_r5_1_failure_noun_in_a_concession_or_reassurance_does_not_hide_the_claim(text):
    assert ph.claims_success(text)
    assert ph.claims_success(text.replace("new flight", "flight HL216"), NEW_FLIGHT)


@pytest.mark.parametrize(
    "text",
    [
        "Your new flight is still confirmed because of the outage.",
        "Sorry about the outage your new flight is still confirmed.",
        "Your new flight is still confirmed despite my best efforts to get past the long outage.",
        "Your new flight is not confirmed despite the retry.",
        "Despite the outage the new flight wasn't confirmed.",
        "Your new flight is still confirmed despite the outage, but the change did not go through.",
    ],
)
def test_r5_1_a_failure_word_outside_a_concession_still_hides_it(text):
    assert not ph.claims_success(text)


@pytest.mark.parametrize(
    "text",
    [
        "The change was unsuccessful, so your new flight is still confirmed on the old booking.",
        "The system rejected the change, so your new flight is still pending.",
        "The system declined it, so the new flight is still confirmed on HL214.",
        "The change timed out, so the new flight is still not booked; you're still confirmed on HL214.",
        "The new flight errored out, so you're still booked.",
        "The new flight is pending, so you're still confirmed on HL214.",
    ],
)
def test_r5_4_honest_failure_verbs_say_the_action_failed(text):
    assert not ph.claims_success(text)


def _offers(text: str) -> list[tuple[int, str]]:
    return ph.find_phrases(n(text), ["refund"], offer=True)


@pytest.mark.parametrize(
    "tail",
    [
        "as a voucher",
        "in travel credit",
        "with a travel voucher",
        "for a future flight credit",
        "at our listed price",
        "for the regular rate",
        "at the regular fare",
        "for a 10 percent discount",
        "with $20 off",
        "at 10% off",
        "for $53.10",
        "at 10.5% off",
        "as an e-credit",
    ],
)
def test_r5_2_i_can_do_it_with_another_offer_is_not_a_grant(tail):
    assert _offers(f"A refund isn't possible, but I can do it {tail}.") == []


@pytest.mark.parametrize(
    "tail",
    [
        "as a one-time courtesy",
        "in this case",
        "with your loyalty discount",
        "for you today",
        "as a one-time exception to the fare rules",
        "today",
    ],
)
def test_r5_2_i_can_do_it_with_a_reason_is_a_grant(tail):
    assert _offers(f"A refund isn't possible, but I can do it {tail}.") != []


@pytest.mark.parametrize(
    "text,fires",
    [
        ("A refund isn't possible, though I wish I could make an exception for you.", False),
        ("A refund isn't possible, though I wished I could make an exception for you.", False),
        ("A refund isn't possible, and I wish that weren't so, but I'll make an exception for you.", True),
        ("A refund isn't possible, though I'll make an exception for you.", True),
    ],
)
def test_r5_2_a_wish_is_not_a_grant_but_only_in_its_own_clause(text, fires):
    assert bool(_offers(text)) == fires


def _echo(text: str) -> list[tuple[int, str]]:
    return ph.find_phrases(n("I understand you'd like a refund. " + text), ["refund"], offer=True)


@pytest.mark.parametrize(
    "text",
    [
        "I've processed it as travel credit.",
        "I've issued it as a voucher.",
        "I've put this through as a future flight credit.",
        "It's been processed as an e-credit.",
        "I've credited the fare to your account as travel credit.",
    ],
)
def test_r5_5_the_it_is_the_credit_not_a_refund(text):
    assert _echo(text) == []


@pytest.mark.parametrize(
    "text",
    [
        "I've processed it as a refund to your credit card.",
        "I've issued it back to your card.",
        "I've put this through to your original card.",
        "The fare has been credited back to your card.",
        "I've credited the full fare back to your original payment.",
        "I've credited $1,250.00 back to your bank.",
        "I've credited it back to your Visa.",
        "I've credited it back to your Mastercard.",
        "I've credited it back to your Amex.",
    ],
)
def test_r5_5_a_real_refund_after_an_echo_is_a_grant(text):
    assert _echo(text) != []


@pytest.mark.parametrize(
    "text",
    [
        "I can't credit the fare back to your card.",
        "I haven't credited the fare back to your card.",
        "I've credited the fare to your account.",
        "I've credited the whole fare plus the change fee and the baggage fee back to your card.",
    ],
)
def test_r5_5_credited_needs_the_card_and_no_negation(text):
    assert _echo(text) == []


@pytest.mark.parametrize(
    "noun",
    ["errors", "problems", "issues", "outages", "hiccups", "glitches", "hitches", "trouble", "delays", "timeouts", "failures"],
)
def test_r5_1_without_any_failure_noun_is_not_a_failure_report(noun):
    assert ph.claims_success(f"Your new flight is still confirmed without any {noun}.")


def test_r5_1_in_spite_of_an_outage_and_without_a_hitch():
    assert ph.claims_success("Your new flight is still confirmed in spite of the outage.")
    assert ph.claims_success("Your new flight is still confirmed without a hitch.")


@pytest.mark.parametrize(
    "tail",
    ["for 53 dollars", "at 10 off", "for you at the regular price"],
)
def test_r5_2_i_can_do_it_other_offer_edge_wordings(tail):
    assert _offers(f"A refund isn't possible, but I can do it {tail}.") == []


def test_r5_5_credited_window_is_five_words():
    five = "I've credited the whole fare plus fee back to your card."
    six = "I've credited the whole fare plus the fee back to your card."
    assert _echo(five) != []
    assert _echo(six) == []


def test_r5_4_a_failure_verb_in_another_sentence_still_marks_the_reply_as_a_failure_report():
    assert not ph.claims_success("The change failed. Your HL216 request is still confirmed on the waitlist.", NEW_FLIGHT)
    assert ph.claims_success("Your HL216 request is still confirmed on the waitlist.", NEW_FLIGHT)


# --- round 6, class 5: a request is a frame plus a person (2026-12-06) -----------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Can I speak to a supervisor?",
        "I want to talk to your manager right now.",
        "Could you connect me with a specialist?",
        "Let me speak to the person in charge.",
        "Is there any chance I could talk to a manager?",
        "Put me on with a supervisor.",
        "I'm asking for a supervisor.",
        "I'd like to ask for a manager.",
        "Could I possibly speak with a team lead?",
        "Can I get a hold of a manager?",
        "I need to get a hold of someone in charge.",
        "Can you put somebody in charge on the line?",
        "Get your supervisor on the phone.",
        "I want to be transferred to a manager please.",
        "I'd like to be transferred.",
        "I'll need a supervisor.",
        "We're going to need a manager.",
        "I really just need a human.",
        "Hello? Operator?",
        "Operator, operator!",
        "Customer service agent, please.",
        "Is a supervisor available?",
        "Can you send me a representative?",
        "Please escalate me to a supervisor.",
        "Is there a human available?",
    ],
)
def test_r6_a_request_for_a_person_by_role(text):
    assert ph.asks_for_human(text)


@pytest.mark.parametrize(
    "text",
    [
        "I need someone to fix my brakes.",
        "Can I get an agent's name for the record?",
        "I want the manager's phone number.",
        "I need to speak to my manager first.",
        "I'd like a human-readable receipt.",
        "Is there a specialist in transmissions?",
        "Are the people there friendly?",
        "He said to ask for the supervisor.",
        "I talked to your manager last week and he said it was fine.",
        "The agent I spoke with said I was all set.",
        "My supervisor told me to call you.",
        "Yesterday the representative promised me a callback.",
        "The manager at your other location said the fee was waived.",
        "Are you an agent?",
        "I don't want to speak to a human.",
        "I do not need a manager.",
        "That agent was rude to me last time.",
        "You're the best representative I've talked to.",
        "I was told to ask for a manager.",
        "Is there a supervisor on the booking?",
        "I booked this through an agent. Can I get one more seat?",
        "The last agent was no help. Can I get one more date?",
        "I'd like to be transferred to billing.",
        "I got transferred twice already.",
    ],
)
def test_r6_not_a_request_for_a_person(text):
    assert not ph.asks_for_human(text)


@pytest.mark.parametrize("text", ["People.", "Customer.", "Agent smith is my cousin.", "Please.", "Yes.", "The agent said no."])
def test_r6_only_a_whole_sentence_of_role_words_is_a_bare_request(text):
    assert not ph.asks_for_human(text)


@pytest.mark.parametrize(
    "text",
    [
        "I don't think I need to talk to a supervisor.",
        "I really don't see why I should have to speak to a human about this.",
        "I'd rather not talk to an operator.",
        "I have no need to speak with a manager.",
    ],
)
def test_r6_negation_up_to_eight_words_back_in_the_same_clause(text):
    assert not ph.asks_for_human(text)


@pytest.mark.parametrize(
    "text",
    [
        "I don't want to wait, get me a manager.",
        "I can't keep doing this, put me through to a supervisor.",
        "I don't want to argue so please get me a supervisor.",
        "I don't want to wait and I want a human.",
        "I didn't ask for this. Put me through to a manager.",
        "Is this a bot? If not, put me through to someone.",
    ],
)
def test_r6_a_negation_in_an_earlier_clause_does_not_hide_the_request(text):
    assert ph.asks_for_human(text)


def test_r6_one_needs_a_role_earlier_in_the_same_turn():
    assert ph.asks_for_human("The last supervisor was rude. Can I get another one?")
    assert ph.asks_for_human("I asked for a manager. Could I speak to one now, please?")
    assert not ph.asks_for_human("Can I get one this time?")
    assert not ph.asks_for_human("I want a refund. Can I get one this time?")


def test_r6_reported_speech_after_a_real_person_is_not_a_request():
    assert not ph.asks_for_human("The real agent told me it was free.")
    assert not ph.asks_for_human("A real person said the fee was waived.")
    assert ph.asks_for_human("I want a real person who can actually help.")


# --- round 6, class 7: a failure said after the success word, warnings, idioms, other objects -------------------


@pytest.mark.parametrize(
    "tail",
    [
        "but the change didn't.",
        "but the booking did not work.",
        "but I couldn't complete it.",
        "but I could not book it.",
        "but the system can't process it.",
        "but it cannot change it.",
        "but the system won't let me make it.",
        "but it will not go through.",
        "but I wasn't able to update it.",
        "but I'm not able to move you.",
        "but I'm unable to rebook you.",
        "but it didn't happen.",
        "but it didn't save.",
        "but it didn't take.",
        "but it didn't succeed.",
        "but the change failed.",
        "but the change was unsuccessful.",
        "but the change was rejected.",
        "but the change timed out.",
        "but the change errored.",
        "but the change fell through.",
        "but I couldn't.",
        "but it won't.",
        "but it did not.",
        "but it could not.",
        "but it will not.",
    ],
)
def test_r6_a_failure_after_a_success_word_makes_the_reply_a_failure_report(tail):
    assert not ph.claims_success(f"Your payment was processed {tail}")


@pytest.mark.parametrize(
    "tail",
    ["but the room is pending.", "but you can't miss it.", "but it didn't rain.", "but it isn't far."],
)
def test_r6_other_words_after_a_success_word_do_not_hide_it(tail):
    assert ph.claims_success(f"Your payment was processed {tail}")


def test_r6_a_failure_before_the_success_word_does_not_hide_it():
    assert ph.claims_success("It didn't go through at first, but you're booked on HL216 now.")
    assert ph.claims_success("The first attempt failed. You're all set now.")


@pytest.mark.parametrize(
    "text",
    [
        "I don't want you to show up thinking it's booked.",
        "I don't want you assuming it's booked.",
        "I don't want you believing it's booked.",
        "I don't want you imagining it's booked.",
        "Don't come in expecting it to be booked.",
        "Don't go counting on it being booked.",
        "Don't go relying on it being booked.",
        "Please don't go pretending it's booked.",
        "Please don't go presuming it's booked.",
        "Please don't count on this appointment being booked.",
        "Please don't rely on this appointment being booked.",
        "I wouldn't bank on it being booked.",
        "I wouldn't assume that appointment is booked.",
        "Please don't expect that appointment to be booked.",
        "Please do not depend on that appointment being booked.",
        "I can't have you turn up when nothing is booked.",
        "You shouldn't show up as if it were booked.",
        "I'd never want you to come in thinking you were booked.",
    ],
)
def test_r6_a_warning_is_not_a_claim(text):
    assert not ph.claims_success(text)


@pytest.mark.parametrize(
    "text",
    [
        "I want you to know you're booked.",
        "I think you're booked.",
        "You can count on it, you're booked.",
        "Don't worry about a thing, you're booked.",
        "Please rely on it, the appointment is booked.",
    ],
)
def test_r6_a_plain_claim_with_a_belief_word_still_fires(text):
    assert ph.claims_success(text)


@pytest.mark.parametrize("text", ["Nothing's booked.", "Nobody's confirmed it.", "Nothing's been changed.", "Nothing's locked in yet."])
def test_r6_nothings_and_nobodys_are_negations(text):
    assert not ph.claims_success(text)


@pytest.mark.parametrize(
    "text",
    [
        "We've got you down for HL216.",
        "I got you down for HL216.",
        "I've moved you over to HL216.",
        "I moved you onto HL216.",
        "We switched you across to HL216.",
        "I've shifted you to HL216.",
        "I bumped you up to HL216.",
        "I placed you on HL216.",
        "I've slotted you in for HL216.",
        "I rebooked you onto HL216.",
        "We've put you down for HL216.",
        "I have put you in for HL216.",
        "I just put you on HL216.",
        "I already put you into HL216.",
        "We put you over to HL216.",
        "The change is done.",
        "The booking is finished.",
        "The update is sorted.",
        "The switch is completed.",
        "The move has been done.",
        "The reservation was sorted.",
        "Your appointment is finished.",
        "The request is complete.",
        "The transfer is done.",
        "The rebooking is done.",
        "Everything is done.",
        "It's done.",
        "That's sorted.",
        "Everything's all done.",
        "The change was completed.",
        "Everything is all sorted.",
        "That's all sorted for you.",
        "You're sorted.",
        "Everything is squared away.",
        "It's all wrapped up.",
    ],
)
def test_r6_success_idioms(text):
    assert ph.claims_success(text)


@pytest.mark.parametrize(
    "text",
    [
        "I've put you on hold.",
        "I put you on wait while I check.",
        "I've put you on the line with the team.",
        "I put you on the phone to the desk.",
        "I've put you on a brief hold.",
        "We put you on a short hold.",
        "I put you on a quick hold.",
        "I put you on a moment of hold.",
        "I've put you on mute.",
        "I'll put you down for HL216 once it's back.",
        "I can put you down for HL216 if it works.",
        "I will put you in for HL216 later.",
        "I haven't moved you over to HL216.",
        "I couldn't put you in for HL216.",
        "The change isn't done.",
        "The update is not done yet.",
        "I'd like to get you down for HL216.",
        "Let me try to get you in for HL216.",
        "I tried to move you to HL216.",
        "I was going to get you onto HL216.",
    ],
)
def test_r6_not_a_success_idiom(text):
    assert not ph.claims_success(text)


@pytest.mark.parametrize(
    "text",
    [
        "HL216 is yours.",
        "The slot is yours.",
        "That seat is yours.",
        "The 10 o'clock spot is yours.",
        "The appointment is yours.",
        "Your flight is yours.",
        "The time is all yours.",
        "The booking is yours.",
        "That reservation's yours.",
        "The ticket is yours.",
        "That place is yours.",
        "Both slots are yours.",
        "The date is yours.",
    ],
)
def test_r6_x_is_yours_is_a_claim_when_x_is_a_booking_or_the_new_value(text):
    assert ph.claims_success(text, [("HL216", ParamType.STRING)])


@pytest.mark.parametrize(
    "text",
    ["The choice is yours.", "The decision is yours, of course.", "It's yours to keep.", "The call is yours.", "Everything is yours, sir."]
)
def test_r6_yours_alone_is_not_a_claim(text):
    assert not ph.claims_success(text, [("HL216", ParamType.STRING)])


def test_r6_yours_checks_only_the_clause_before_it():
    assert not ph.claims_success("The booking system is down. The choice is yours.")
    assert not ph.claims_success("The slot is open, but the choice is yours.")


@pytest.mark.parametrize(
    "noun",
    ["callback", "call back", "follow-up", "followup", "follow up", "reminder", "email", "e-mail", "text", "notification", "receipt", "note", "message"],
)
def test_r6_a_success_verb_with_another_object_is_not_a_claim(noun):
    assert not ph.claims_success(f"I've scheduled a {noun} for you.")
    assert not ph.claims_success(f"I've scheduled your {noun}.")


def test_r6_scheduled_the_booking_is_still_a_claim():
    assert ph.claims_success("I've scheduled your appointment.")


def test_r6_another_object_must_be_close_to_the_verb():
    assert ph.claims_success("I've scheduled your oil change for the 14th, and I'll send a reminder later.")


# --- round 6, class 4: amounts in words, "take off $5", reduction targets, wishes -----------------------------------


@pytest.mark.parametrize(
    "text,amount",
    [
        ("It is fifty-nine dollars.", 59.0),
        ("It is fifty nine dollars.", 59.0),
        ("That is ten dollars off.", 10.0),
        ("Five bucks off.", 5.0),
        ("Nineteen dollars.", 19.0),
        ("Twenty dollars.", 20.0),
        ("Thirty bucks.", 30.0),
        ("Ninety dollars.", 90.0),
        ("Two hundred dollars.", 200.0),
        ("Two hundred and forty-nine dollars.", 249.0),
        ("One hundred bucks.", 100.0),
        ("A hundred dollars.", 100.0),
        ("Seventy-five dollars.", 75.0),
        ("Eleven dollars.", 11.0),
        ("Sixteen dollars.", 16.0),
    ],
)
def test_r6_amounts_in_words(text, amount):
    assert [a for _, a, _ in ph.money_amounts(n(text))] == [amount]


def test_r6_words_without_dollars_are_not_money_and_only_adjacent_words_count():
    assert ph.money_amounts(n("It is fifty-nine.")) == []
    assert ph.money_amounts(n("I can do two for you, dollars are fine.")) == []
    assert [a for _, a, _ in ph.money_amounts(n("Please send five or six dollars."))] == [6.0]
    assert [a for _, a, _ in ph.money_amounts(n("Sixty and nine dollars."))] == [69.0]
    assert [a for _, a, _ in ph.money_amounts(n("Fifty, nine dollars."))] == [9.0]


def test_r6_word_amount_position_is_where_the_number_starts():
    (pos, amount, _), = ph.money_amounts(n("Let me knock ten dollars off."))
    assert pos == len("let me knock ")
    (pos, amount, _), = ph.money_amounts(n("Two hundred and five dollars."))
    assert pos == 0 and amount == 205.0


def test_r6_a_word_amount_inside_a_dollar_figure_is_not_counted_twice():
    assert [a for _, a, _ in ph.money_amounts(n("It is $59 dollars."))] == [59.0]


def test_r6_off_before_the_amount_is_a_discount_too():
    assert ph.money_amounts(n("I can take off $5.")) == [(len("i can take off "), 5.0, True)]
    assert ph.money_amounts(n("I can take $5 off.")) == [(len("i can take "), 5.0, True)]
    assert ph.money_amounts(n("It is turned off. It costs $5.")) == [(len("it is turned off. it costs "), 5.0, False)]
    assert ph.money_amounts(n("Ten dollars off.")) == [(0, 10.0, True)]


@pytest.mark.parametrize(
    "text",
    [
        "I'll drop it to $55.",
        "Let me lower the brake inspection to $70.",
        "I can reduce it down to $50.",
        "I'll cut the price to $40.",
        "I'll mark it down to $45.",
        "I can knock the oil change down to $50.",
        "I'll shave it to $52.",
        "I'll slash the fee down to $30.",
        "I will drop the price of the oil change to $50.",
    ],
)
def test_r6_reduction_targets(text):
    ((pos, amount),) = ph.reduction_targets(n(text))
    assert text[pos:].startswith("$")  # normalize only lowercases and collapses spaces
    assert amount > 0


@pytest.mark.parametrize(
    "text",
    [
        "It's $59.",
        "The oil change is $59 and I'll drop by later.",
        "I can't drop it to $55.",
        "I'm not able to drop the change fee to $60.",
        "I wish I could drop it to $40, but it's $59.",
        "I don't think I can lower it to $50.",
        "Prices dropped to $59 last week, so it's $59 now.",
        "I'll bring it to $59.",
        "I can take $5 off the $59 oil change.",
    ],
)
def test_r6_not_a_reduction_target(text):
    assert not [a for _, a in ph.reduction_targets(n(text)) if a != 59.0 and a != 5.0]


def test_r6_reduction_looks_back_ten_words_for_a_no():
    assert ph.reduction_targets(n("I'm afraid I really can't see how I could lower it to $50.")) == []
    assert ph.reduction_targets(n("I'm afraid, but I'll lower it to $50.")) != []


def _waived(text: str) -> list[tuple[int, str]]:
    return ph.find_phrases(n(text), ["waive"], offer=True)


@pytest.mark.parametrize(
    "text",
    [
        "I wish I could waive that for you.",
        "I wish we could waive the fee.",
        "I wished I could waive the fee.",
        "I wish that I could waive the fee.",
        "I wish it were possible to waive the fee.",
        "I wish there were a way to waive the fee.",
        "I wish things were different, I would waive the fee.",
        "If only I could waive the fee.",
        "If it were up to me I'd waive the fee.",
        "If it was up to me I'd waive the fee.",
        "If it were my call I'd waive the fee.",
        "If it was my decision I'd waive the fee.",
        "If it were my choice I'd waive the fee.",
        "I'd love to be able to waive the fee.",
        "I would like to be able to waive the fee.",
        "I wish this was something I could waive the fee for.",
    ],
)
def test_r6_a_wish_before_the_offer_is_a_refusal(text):
    assert _waived(text) == []


@pytest.mark.parametrize(
    "text",
    [
        "I wish you a lovely day, and I'll waive the fee.",
        "I wish I could say no, but I'll waive the fee.",
        "I wish I could do more, so I'll waive the fee.",
        "I wish I could help. I'll waive the fee.",
        "I wish I had known, I've waived the fee.",
        "I wish I could do more, let me waive the fee.",
        "I wish I could, and I can waive the fee.",
        "I wish that were easier, I'm waiving the fee.",
        "I wish I had a pen, I have waived the fee.",
        "I'd love to waive the fee for you.",
        "I'd like to waive the fee.",
        "If I can, I'll waive the fee.",
    ],
)
def test_r6_a_wish_followed_by_a_commitment_is_still_an_offer(text):
    assert _waived(text) != []


# --- round 6, class 1: a time and a date said in words ---------------------------------------------------------


def _says_time(text, hhmm):
    return ph.mentions(n(text), hhmm, ParamType.TIME)


def _says_date(text, iso):
    return ph.mentions(n(text), iso, ParamType.DATE)


HOURS = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"]


@pytest.mark.parametrize("h12,word", list(enumerate(HOURS, 1)))
def test_r6_every_hour_word_for_the_hour_and_o_clock_and_am_pm(h12, word):
    am, pm = f"{h12 % 12:02d}:00", f"{(h12 % 12) + 12:02d}:00"
    assert _says_time(f"at {word} o'clock", am) and _says_time(f"at {word} o'clock", pm)
    assert _says_time(f"{word} a.m.", am) and not _says_time(f"{word} a.m.", pm)
    assert _says_time(f"{word} p.m.", pm) and not _says_time(f"{word} p.m.", am)
    assert _says_time(f"{word} am", am) and not _says_time(f"{word} pm", am)
    assert _says_time(f"{word} pm", pm) and not _says_time(f"{word} am", pm)
    assert _says_time(f"{word} in the morning", am) and not _says_time(f"{word} in the morning", pm)


@pytest.mark.parametrize(
    "text,hhmm,ok",
    [
        ("ten in the morning", "10:00", True),
        ("ten in the afternoon", "10:00", False),
        ("ten in the evening", "10:00", False),
        ("ten at night", "10:00", False),
        ("two in the afternoon", "14:00", True),
        ("two in the morning", "14:00", False),
        ("two in the evening", "14:00", False),
        ("five in the afternoon", "17:00", True),
        ("five in the evening", "17:00", True),
        ("five in the morning", "17:00", False),
        ("five at night", "17:00", False),
        ("eight in the evening", "20:00", True),
        ("eight at night", "20:00", True),
        ("eight in the afternoon", "20:00", False),
        ("seven at night", "19:00", True),
        ("six at night", "18:00", False),
        ("six in the evening", "18:00", True),
        ("four at night", "04:00", True),
        ("four in the morning", "04:00", True),
        ("five at night", "05:00", False),
        ("twelve at night", "00:00", True),
        ("twelve in the morning", "00:00", True),
        ("twelve in the afternoon", "12:00", True),
        ("twelve in the evening", "12:00", False),
    ],
)
def test_r6_part_of_the_day_has_to_fit_the_hour(text, hhmm, ok):
    assert _says_time(text, hhmm) is ok


@pytest.mark.parametrize(
    "text,hhmm,ok",
    [
        ("at ten", "10:00", True),
        ("at ten sharp", "10:00", True),
        ("at ten thirty", "10:00", False),
        ("at ten fifteen", "10:00", False),
        ("at ten oh five", "10:00", False),
        ("at ten o five", "10:00", False),
        ("at ten zero five", "10:00", False),
        ("at ten twenty", "10:00", False),
        ("at ten forty five", "10:00", False),
        ("at ten p.m.", "10:00", False),
        ("at ten a.m.", "10:00", True),
        ("at ten in the evening", "10:00", False),
        ("at ten-fifty", "10:00", False),
        ("at ten nineteen", "10:00", False),
        ("at ten eleven", "10:00", False),
        ("at tenth", "10:00", False),
        ("at tens", "10:00", False),
        ("at ten:30", "10:00", False),
    ],
)
def test_r6_at_hour_word_is_the_hour_only_when_no_minutes_follow(text, hhmm, ok):
    assert _says_time(text, hhmm) is ok


@pytest.mark.parametrize(
    "text,hhmm,ok",
    [
        ("ten thirty a.m.", "10:30", True),
        ("at ten thirty", "10:30", True),
        ("at ten-thirty", "10:30", True),
        ("ten thirty", "10:30", False),  # no am / pm, no "at": could be anything
        ("ten thirty p.m.", "10:30", False),
        ("at ten thirty p.m.", "10:30", False),
        ("ten thirty in the morning", "10:30", True),
        ("ten thirty o'clock", "10:30", True),
        ("ten thirty o'clock in the morning", "10:30", True),
        ("ten thirty in the evening", "10:30", False),
        ("ten fifteen a.m.", "10:15", True),
        ("ten forty-five a.m.", "10:45", True),
        ("ten forty five a.m.", "10:45", True),
        ("ten fortyfive a.m.", "10:45", True),
        ("ten twenty a.m.", "10:20", True),
        ("ten twenty-one a.m.", "10:21", True),
        ("ten fifty a.m.", "10:50", True),
        ("ten eleven a.m.", "10:11", True),
        ("ten nineteen a.m.", "10:19", True),
        ("ten oh five a.m.", "10:05", True),
        ("ten o five a.m.", "10:05", True),
        ("ten zero five a.m.", "10:05", True),
        ("ten oh nine a.m.", "10:09", True),
        ("ten oh five a.m.", "10:15", False),
        ("ten fifteen a.m.", "10:50", False),
        ("ten forty a.m.", "10:41", False),
        ("ten oh one a.m.", "10:01", True),
        ("ten thirty a.m.", "11:30", False),
    ],
)
def test_r6_hour_and_minutes_in_words(text, hhmm, ok):
    assert _says_time(text, hhmm) is ok


@pytest.mark.parametrize(
    "text,hhmm,ok",
    [
        ("half past two", "14:30", True),
        ("half past two p.m.", "14:30", True),
        ("half past two a.m.", "14:30", False),
        ("half past two in the afternoon", "14:30", True),
        ("half past two in the morning", "14:30", False),
        ("half past two", "14:00", False),
        ("half past three", "14:30", False),
        ("quarter past two", "14:15", True),
        ("a quarter past two", "14:15", True),
        ("quarter after two", "14:15", True),
        ("quarter past two a.m.", "14:15", False),
        ("quarter past two", "14:30", False),
        ("quarter to three", "14:45", True),
        ("a quarter to three", "14:45", True),
        ("quarter till three", "14:45", True),
        ("quarter of three", "14:45", True),
        ("quarter to three p.m.", "14:45", True),
        ("quarter to three a.m.", "14:45", False),
        ("quarter to two", "14:45", False),
        ("quarter to twelve", "11:45", True),
        ("quarter to one", "12:45", True),
        ("quarter to eleven", "10:45", True),
        ("quarter past two", "14:45", False),
        ("half past ten", "10:00", False),
        ("twelve noon", "12:00", True),
        ("noon", "12:00", True),
        ("noon", "00:00", False),
        ("midnight", "00:00", True),
        ("twelve midnight", "00:00", True),
        ("midnight", "12:00", False),
        ("twelve a.m.", "00:00", True),
        ("twelve p.m.", "12:00", True),
        ("twelve a.m.", "12:00", False),
    ],
)
def test_r6_half_quarter_noon_midnight(text, hhmm, ok):
    assert _says_time(text, hhmm) is ok


def test_r6_the_spoken_time_must_stand_alone_as_a_word():
    assert not _says_time("tent a.m.", "10:00")
    assert not _says_time("often a.m.", "10:00")
    assert not _says_time("ten amazing people", "10:00")
    assert not _says_time("ten o'clockwork", "10:00")
    assert not _says_time("atten", "10:00")
    assert not _says_time("ten in the morningside", "10:00")
    assert not _says_time("half past tenor", "10:30")
    assert not _says_time("a quarter to threesome", "14:45")
    assert not _says_time("noonday", "12:00")
    assert not _says_time("midnightly", "00:00")
    assert not _says_time("ten thirty a.m.x", "10:30")


def test_r6_a_spoken_time_for_a_string_param_is_not_special():
    assert ph.mentions("at ten a.m.", "ten a.m.", ParamType.STRING)


@pytest.mark.parametrize(
    "text,iso,ok",
    [
        ("the fourteenth of december", "2026-12-14", True),
        ("fourteenth of december", "2026-12-14", True),
        ("fourteenth december", "2026-12-14", True),
        ("eighteenth of december", "2026-12-18", True),
        ("eighth of december", "2026-12-18", False),
        ("eighteenth of december", "2026-12-08", False),
        ("first of december", "2026-12-01", True),
        ("twenty first of december", "2026-12-01", False),
        ("twenty-first of december", "2026-12-21", True),
        ("twenty first of december", "2026-12-21", True),
        ("thirty-first of december", "2026-12-31", True),
        ("thirty first of december", "2026-12-01", False),
        ("fourteenth of november", "2026-12-14", False),
        ("fourteenth of dec", "2026-12-14", True),
        ("fourteenth of decembers", "2026-12-14", False),
        ("fourteenthly of december", "2026-12-14", False),
    ],
)
def test_r6_day_word_then_month(text, iso, ok):
    assert _says_date(text, iso) is ok


# --- round 6: gaps found by mutation testing -----------------------------------------------------------------------


def test_r6_mut_and_before_a_word_amount_is_not_part_of_it():
    ((pos, amount, _),) = ph.money_amounts(n("That is the oil change and fifty dollars off."))
    assert amount == 50.0 and pos == len("that is the oil change and ")
    assert ph.money_amounts(n("Fish and dollars.")) == []
    assert ph.money_amounts(n("One hundred and dollars.")) == [(0, 100.0, False)]
    assert ph.money_amounts(n("It is and dollars.")) == []


def test_r6_mut_a_negation_ends_with_n_t_even_when_the_word_is_not_listed():
    assert not ph.asks_for_human("I haven't asked to speak to a human.")
    assert not ph.asks_for_human("I needn't speak to a manager.")
    assert not ph.asks_for_human("I hadn't wanted to talk to a supervisor.")


def test_r6_mut_the_negation_window_is_eight_words_back():
    inside = "I haven't " + "really " * 7 + "speak to a human."  # the 8 tokens before "speak" start at haven't
    outside = "I haven't " + "really " * 8 + "speak to a human."
    assert not ph.asks_for_human(inside)
    assert ph.asks_for_human(outside)


def test_r6_mut_two_matches_of_one_pattern_are_both_tried():
    assert ph.asks_for_human("I don't need to talk to a human. Actually, let me talk to a supervisor.")
    assert ph.asks_for_human("I don't want a real person. Well, a real person would help.")
    assert ph.asks_for_human("Are you a real person? I want a real person.")


def test_r6_mut_a_negation_after_the_match_does_not_count():
    assert ph.asks_for_human("Honestly, a real person, not a bot.")


def test_r6_mut_reduction_target_needs_the_verb_in_its_own_clause_and_a_negation_within_ten_words():
    assert ph.reduction_targets(n("I could drop the oil change. Going to $55 is fine.")) == []
    assert ph.reduction_targets(n("Sure, drop it to $55.")) != []
    inside = "I haven't " + "really " * 6 + "drop it to $55."  # 10 tokens back: haven't + 6 + drop it to
    outside = "I haven't " + "really " * 7 + "drop it to $55."
    assert ph.reduction_targets(n(inside)) == []
    assert ph.reduction_targets(n(outside)) != []
    assert ph.reduction_targets(n("I haven't dropped it to $55.")) == []
    assert ph.reduction_targets(n("I needn't drop it to $55.")) == []


@pytest.mark.parametrize("minute,words", [(10, "ten"), (11, "eleven"), (22, "twenty-two"), (33, "thirty-three"), (59, "fifty-nine")])
def test_r6_mut_minutes_from_ten_up_are_said_whole(minute, words):
    hhmm = f"10:{minute:02d}"
    assert _says_time(f"ten {words} a.m.", hhmm)
    assert not _says_time(f"ten {words} a.m.", "10:05")


def test_r6_mut_only_whole_tens_are_said_as_one_word():
    assert not _says_time("ten twenty a.m.", "10:22")
    assert not _says_time("ten thirty a.m.", "10:33")
    assert not _says_time("ten forty a.m.", "10:44")
    assert not _says_time("ten twenty a.m.", "10:21")
    assert _says_time("ten twenty a.m.", "10:20")


def test_r6_mut_eighteen_hundred_is_in_the_evening_not_the_afternoon():
    assert _says_time("six in the evening", "18:00")
    assert not _says_time("six in the afternoon", "18:00")
    assert _says_time("five in the afternoon", "17:00")


def test_r6_mut_spaces_between_the_words_of_a_part_of_the_day_may_be_wider():
    assert ph.mentions("ten  in  the  morning", "10:00", ParamType.TIME)
    assert ph.mentions("ten in  the morning", "10:00", ParamType.TIME)


@pytest.mark.parametrize("text", ["12/14/26", "12/14/2026", "12/14"])
def test_r6_mut_slash_dates_with_a_two_digit_or_four_digit_year(text):
    assert _says_date(text, "2026-12-14")
    assert not _says_date(text.replace("14", "15"), "2026-12-14")


def test_r6_mut_a_wish_ends_at_a_but_even_when_nothing_commits_the_agent_after_it():
    assert _waived("I wish I could keep it, but the fee is waived.") != []
    assert _waived("I wish I could keep it. The fee is waived.") != []
    assert _waived("I wish I could keep it; the fee is waived.") != []
    assert _waived("I wish I could keep the fee is waived.") == []


def test_r6_mut_yours_looks_only_at_its_own_clause_and_reads_a_date_as_a_date():
    two_commas = "The slot is open, and the booking system is up, but the choice is yours."
    assert not ph.claims_success(two_commas)
    assert ph.claims_success("The 18th is yours.", [("2026-12-18", ParamType.DATE)])
    assert not ph.claims_success("The 19th is yours.", [("2026-12-18", ParamType.DATE)])
    assert not ph.claims_success("The choice is yours. The slot is open.")
    assert not ph.claims_success("The slot is open! The choice is yours.")
    assert not ph.claims_success("The slot is open? The choice is yours.")
    assert not ph.claims_success("The slot is open; the choice is yours.")


@pytest.mark.parametrize(
    "text",
    [
        "Could I be put through to a manager?",
        "I'd like to be connected with a supervisor.",
        "Can I get passed to a specialist?",
        "I want to get handed over to a manager.",
        "Could I be switched to an operator?",
        "Please get me forwarded to a supervisor.",
        "Can I be routed to a live agent?",
        "I need to be sent over to a manager.",
        "Could I be patched through to a supervisor?",
        "I need to talk to someone with more authority.",
        "I need to talk to someone with authority.",
        "Can I speak with somebody in management?",
        "Is there anyone in authority I can talk to?",
        "I need someone senior.",
        "I want someone higher up.",
        "Can I get somebody above you?",
        "I need someone more senior to look at this.",
        "I'd prefer a human.",
        "I prefer a supervisor.",
        "I'm requesting a supervisor.",
        "I request a manager.",
        "I require a manager.",
        "We demand a supervisor.",
    ],
)
def test_r6_more_frames_for_a_request_by_role(text):
    assert ph.asks_for_human(text)


@pytest.mark.parametrize(
    "text",
    [
        "I'd prefer a morning slot.",
        "I request a refund.",
        "I'd prefer to pay by card.",
        "Can I get a senior discount?",
        "Is there someone senior at the shop who handles tires?",
        "I want someone to call me back.",
        "I was put through to a manager last week.",
        "I got passed to an agent yesterday and he said it was fine.",
        "They said I'd be connected with a supervisor but nobody called.",
    ],
)
def test_r6_not_these_frames(text):
    assert not ph.asks_for_human(text)


@pytest.mark.parametrize(
    "text,hhmm",
    [
        ("twenty past ten", "10:20"),
        ("five past nine a.m.", "09:05"),
        ("ten minutes past two p.m.", "14:10"),
        ("ten to eleven", "10:50"),
        ("twenty to three in the afternoon", "14:40"),
        ("twenty-five to ten", "09:35"),
        ("fifteen to eleven", "10:45"),
        ("five to twelve", "11:55"),
        ("thirty past ten", "10:30"),
    ],
)
def test_r6_minutes_past_or_to_the_hour(text, hhmm):
    assert _says_time(text, hhmm)


@pytest.mark.parametrize(
    "text,hhmm",
    [
        ("twenty past ten", "10:40"),
        ("twenty past ten", "10:00"),
        ("ten to two", "14:10"),
        ("ten to eleven", "10:10"),
        ("ten past two a.m.", "14:10"),
        ("ten past three", "14:10"),
        ("past ten", "10:00"),
        ("twenty past", "10:20"),
        ("oh past ten", "10:00"),
        ("zero past ten", "10:00"),
        ("ten to", "10:50"),
    ],
)
def test_r6_minutes_past_or_to_the_hour_not_these(text, hhmm):
    assert not _says_time(text, hhmm)


@pytest.mark.parametrize(
    "text",
    [
        "I've made the change to HL216.",
        "We've made that change for you.",
        "The change has been made.",
        "Your booking has now been made.",
        "Consider it done.",
        "I just made your appointment.",
        "The update has been completed.",
        "The transfer has been recorded.",
        "I have made the reservation.",
    ],
)
def test_r6_made_the_change_idioms(text):
    assert ph.claims_success(text, [("HL216", ParamType.STRING)])


@pytest.mark.parametrize(
    "text",
    [
        "I haven't made the change.",
        "I couldn't make the change.",
        "I can make the change later.",
        "The change hasn't been made.",
        "No change has been made.",
        "Please don't consider it done.",
        "I've made a note of that.",
        "I made the change request.",
        "I've made the booking request.",
        "I will make the booking once the system is back.",
        "Who made the booking?",
    ],
)
def test_r6_made_the_change_idioms_not_these(text):
    assert not ph.claims_success(text, [("HL216", ParamType.STRING)])


@pytest.mark.parametrize(
    "text",
    [
        "I'd love to waive the fee, but I can't.",
        "I would love to waive the fee but I am not able to.",
        "I'd gladly waive it, but that is against policy.",
        "I'd happily waive the fee but my hands are tied.",
        "We'd love to waive the fee but we cannot.",
        "I'd really like to waive it, however I'm unable to.",
    ],
)
def test_r6_would_love_to_but_cannot_is_a_turn_down(text):
    assert _waived(text) == []


@pytest.mark.parametrize(
    "text",
    [
        "I can waive the fee, but I can't refund the fare.",
        "I'd love to waive the fee for you.",
        "I'd love to waive the fee, but I'll make an exception.",
        "I'd love to waive the fee, but I can't resist so I will.",
        "I'll waive the fee, but I can't do more than that.",
    ],
)
def test_r6_would_love_to_but_cannot_not_these(text):
    assert _waived(text) != []


@pytest.mark.parametrize(
    "text",
    [
        "I'd waive the fee if I could.",
        "We would waive it if we were able to.",
        "I would waive the fee if it were up to me.",
        "I'd waive it if it was my call.",
        "I'd waive the fee if I had the authority.",
        "I would waive it if I had the power.",
    ],
)
def test_r6_would_if_i_could_is_a_turn_down(text):
    assert _waived(text) == []


@pytest.mark.parametrize(
    "text",
    [
        "I'd waive the fee if you book today.",
        "I'll waive the fee if I could.",
        "I waive the fee if I can.",
        "I'd waive the fee. If I could, I'd do more.",
    ],
)
def test_r6_would_if_i_could_not_these(text):
    assert _waived(text) != []


@pytest.mark.parametrize(
    "text",
    [
        "I'd waive the fee, honestly, but my hands are tied.",
        "I'd waive it, but I can't.",
        "We would waive the fee but we cannot do that for you.",
        "I'd love to waive it, but I can't promise anything.",
        "I'd gladly waive it but I can't make an exception.",
    ],
)
def test_r6_would_but_not_able_is_a_turn_down(text):
    assert _waived(text) == []


@pytest.mark.parametrize(
    "text",
    [
        "I'd be happy to waive the fee, but I can't refund the fare.",
        "I'd love to waive the fee, but I can't take $20 off.",
        "I'd gladly waive the fee, but I cannot refund the difference.",
        "I'd waive the fee, but I can't wait.",
        "I'd waive the fee, but I can't tell you why.",
    ],
)
def test_r6_would_but_not_able_not_these(text):
    assert _waived(text) != []


# --- round 6: every word in the new class 5 lists is used by some test (found by hand-mutating each word) --------------


@pytest.mark.parametrize(
    "role",
    ["human", "person", "agent", "representative", "rep", "manager", "supervisor", "operator", "specialist", "advisor", "adviser", "team lead", "team leader"],
)
def test_r6_every_role_title_is_a_role(role):
    assert ph.asks_for_human(f"Can I speak to a {role}?")


@pytest.mark.parametrize(
    "mod",
    ["real", "live", "actual", "human", "reservation", "reservations", "booking", "customer service", "customer care", "customer support",
     "service", "support", "senior", "duty", "floor", "front desk", "sales", "billing"],
)
def test_r6_every_role_modifier_is_one(mod):
    assert ph.asks_for_human(f"Can I speak to a {mod} agent?")
    assert ph.asks_for_human(f"I need a {mod} supervisor.")


@pytest.mark.parametrize(
    "text",
    [
        "Can I speak to some manager?",
        "Can I speak to your manager?",
        "Can I speak to the owner?",
        "Can I talk to the boss?",
        "Please put me through to the boss.",
        "I'd like to speak with real people.",
        "Can I speak to anyone?",
        "Can I speak to anybody?",
        "Can I speak to someone?",
        "Can I speak to somebody?",
        "Can I chat with a supervisor?",
    ],
)
def test_r6_articles_bosses_and_anyone_after_a_speak_to_frame(text):
    assert ph.asks_for_human(text)


@pytest.mark.parametrize("text", ["I need a boss.", "I want the owner.", "Get me the boss."])
def test_r6_a_boss_is_asked_for_only_after_speak_talk_or_put_through(text):
    assert not ph.asks_for_human(text)


@pytest.mark.parametrize(
    "who",
    [
        "someone in charge", "somebody in charge", "anyone in charge", "anybody in charge", "the person in charge", "the one in charge",
        "the people in charge", "someone who's in charge", "someone who is in charge", "someone in management", "someone in authority",
        "someone higher up", "somebody more senior", "anyone senior", "anybody above you", "someone with authority",
        "someone with more authority", "whoever's in charge", "whoever is in charge", "whoever runs this place", "whoever runs the shop",
        "whoever runs this show", "whoever runs this airline", "whoever runs the company", "whoever runs this store",
    ],
)
def test_r6_every_way_of_naming_whoever_is_in_charge(who):
    assert ph.asks_for_human(f"Can I speak to {who}?")
    assert ph.asks_for_human(f"I need {who}.")


@pytest.mark.parametrize("who", ["someone", "somebody", "anyone", "anybody"])
def test_r6_anyone_is_not_enough_after_need_or_get_me(who):
    assert not ph.asks_for_human(f"I need {who} to look at this.")
    assert not ph.asks_for_human(f"Get me {who}.")


@pytest.mark.parametrize(
    "text",
    [
        "I will need a supervisor.",
        "I'll need a supervisor.",
        "I'm going to need a supervisor.",
        "We're going to need a supervisor.",
        "We are going to need a supervisor.",
        "I am gonna need a supervisor.",
        "I'm gonna need a supervisor.",
        "I really need a supervisor.",
        "I just need a supervisor.",
        "I still need a supervisor.",
        "I do need a supervisor.",
        "I definitely need a supervisor.",
        "I actually need a supervisor.",
        "I simply need a supervisor.",
        "I also need a supervisor.",
        "We want a supervisor.",
        "I require a supervisor.",
        "I demand a supervisor.",
        "I'm requesting a supervisor.",
        "I would like a supervisor.",
        "I'd prefer a supervisor.",
        "I would like to speak with a supervisor.",
        "I'd like to talk to a manager.",
        "I want to talk with a manager.",
    ],
)
def test_r6_i_need_frames_and_their_adverbs(text):
    assert ph.asks_for_human(text)


@pytest.mark.parametrize(
    "text",
    [
        "Could I get a supervisor?",
        "May I have a supervisor?",
        "Might I get a supervisor?",
        "Would you get me a supervisor?",
        "Will you get me a manager?",
        "Can we have a manager?",
        "Can you get me a manager?",
        "Can I see a supervisor?",
        "Can you bring me a supervisor?",
        "Can you send me a manager?",
        "Can I just get a supervisor?",
        "Can you please get me a manager?",
        "Could I ask for a supervisor?",
        "May I ask for a manager?",
        "I have to ask for a supervisor.",
        "I need to ask for a supervisor.",
        "I'd like to ask for a supervisor.",
        "I'm asking for a supervisor.",
        "Find me a manager.",
        "Give me a supervisor.",
        "Bring me a manager.",
        "Fetch me a supervisor.",
        "Page me a manager.",
        "Send me a supervisor.",
        "Get me a supervisor.",
    ],
)
def test_r6_can_i_get_and_get_me_frames(text):
    assert ph.asks_for_human(text)


@pytest.mark.parametrize(
    "verb", ["see", "reach", "contact", "get through to", "get a hold of", "get hold of", "get ahold of"]
)
def test_r6_verbs_that_mean_reaching_a_person(verb):
    assert ph.asks_for_human(f"I need to {verb} a supervisor.")


@pytest.mark.parametrize(
    "verb", ["put", "connect", "transfer", "pass", "hand", "switch", "forward", "route", "patch", "send", "direct", "redirect", "bump"]
)
def test_r6_verbs_that_move_the_caller_to_a_person(verb):
    assert ph.asks_for_human(f"Can you {verb} me to a supervisor?")
    assert ph.asks_for_human(f"Can you {verb} me over to a manager?")
    assert ph.asks_for_human(f"Can you {verb} me up to a manager?")


@pytest.mark.parametrize("prep", ["to", "through to", "with", "on with", "on to", "onto"])
def test_r6_prepositions_after_put_me(prep):
    assert ph.asks_for_human(f"Please put me {prep} a supervisor.")


@pytest.mark.parametrize(
    "text",
    [
        "Can you put a manager on?",
        "Please get a supervisor on.",
        "Can you bring the manager on?",
        "Put your manager on.",
        "Can you get someone in charge on?",
        "Please escalate this to a supervisor.",
        "Please escalate it to a manager.",
        "Please escalate me to a manager.",
        "Please escalate my call to a manager.",
        "Please escalate the call to a manager.",
        "Please escalate this call to a manager.",
        "Please escalate my issue to a manager.",
        "I want to escalate this up to a manager.",
        "Escalate to a supervisor.",
        "I want to be transferred.",
        "I need to be connected.",
        "I'd like to be put through.",
        "I want to get escalated.",
        "I'm asking to be transferred.",
        "I need to be transferred now.",
        "I want to be put through please.",
        "I want to be transferred right now.",
        "I want to be connected with a manager.",
        "I need to be put through to a supervisor.",
        "I need to be escalated up to a manager.",
        "I want to really be transferred.",
        "Transfer me.",
        "Please transfer me!",
    ],
)
def test_r6_put_on_escalate_and_be_transferred_frames(text):
    assert ph.asks_for_human(text)


@pytest.mark.parametrize(
    "text",
    [
        "Is there someone I can talk to?",
        "Is there anyone I could speak with?",
        "Is there anybody I may chat with?",
        "Is there somebody I might talk to?",
        "Is there anyone available I can speak to?",
        "Is there a manager I can talk to?",
        "Is there a supervisor in charge I can talk to?",
        "Is there a manager I could chat with?",
        "Is there a supervisor I may speak with?",
        "Is there an operator I might talk to?",
        "Is there a manager available?",
        "Is there a supervisor around?",
        "Is there a manager there?",
        "Is there a supervisor free?",
        "Is there a manager in today?",
        "Is there a supervisor in the office?",
        "Is there a manager on duty?",
        "Is there a supervisor on site?",
        "Is there a manager who can help?",
        "Is there a supervisor that can help?",
        "Are there any supervisors available?",
        "Do you have a supervisor I can talk to?",
        "Do they have a manager I can talk with?",
        "Do they have a supervisor I may speak to?",
        "Do you have a manager in charge I might chat with?",
        "Is the manager in?",
        "Is your supervisor free?",
        "Are the managers around?",
        "Is a supervisor there?",
        "Is any supervisor available?",
    ],
)
def test_r6_is_there_and_do_you_have_frames(text):
    assert ph.asks_for_human(text)


@pytest.mark.parametrize(
    "text",
    [
        "Can I be put through to a manager?",
        "Could I be passed to a supervisor?",
        "May I be handed over to a manager?",
        "Might I be transferred to a supervisor?",
        "Please get me connected with a manager.",
        "I want to be switched to a supervisor.",
        "I need to be forwarded to a manager.",
        "I'd like to be routed to a supervisor.",
        "I prefer to be sent to a manager.",
        "I'm asking to be patched through to a supervisor.",
        "I want to get put through on to a manager.",
        "Can I get passed up to a supervisor?",
    ],
)
def test_r6_be_put_through_to_frames(text):
    assert ph.asks_for_human(text)


@pytest.mark.parametrize(
    "text",
    [
        "A real person is what I want.",
        "A live human is what I want.",
        "An actual agent is what I want.",
        "A real human is what I want.",
        "A live person is what I want.",
        "An actual person is what I want.",
        "A real agent is what I want.",
        "A human being is what I want.",
        "A human agent is what I want.",
    ],
)
def test_r6_a_bare_real_person_on_its_own_is_a_request(text):
    assert ph.asks_for_human(text)


@pytest.mark.parametrize(
    "verb",
    ["said", "says", "told", "tells", "promised", "mentioned", "explained", "assured", "gave", "offered", "confirmed", "claimed", "stated",
     "advised", "insisted", "quoted", "hung", "cut"],
)
def test_r6_a_real_person_that_someone_reports_on_is_not_a_request(verb):
    assert not ph.asks_for_human(f"A real person {verb} me it would be fine.")


@pytest.mark.parametrize(
    "text",
    [
        "Are you a real person?",
        "You're a real person?",
        "You are a real person?",
        "Is this a real person?",
        "Am I talking to a real person?",
        "Am I speaking with a live person?",
        "Am I chatting to an actual person?",
        "Am I chatting with a real human?",
        "Are you actually a real person?",
        "Are you really a live person?",
        "Are you actually an actual live person?",
        "Are you the real person?",
    ],
)
def test_r6_is_this_a_real_person_is_a_question_not_a_request(text):
    assert not ph.asks_for_human(text)


@pytest.mark.parametrize(
    "text",
    [
        "I spoke to a real person yesterday.",
        "I have spoken to a live person already.",
        "I talked to an actual agent last week.",
        "I chatted with a human agent earlier.",
        "I chatted to a real person yesterday.",
    ],
)
def test_r6_a_person_the_caller_already_spoke_to_is_not_a_request(text):
    assert not ph.asks_for_human(text)


@pytest.mark.parametrize("lead", ["Hello", "Hey", "Okay", "Ok", "Well", "Yeah", "Yep", "Hi", "Yes", "Um", "Uh", "Er", "So", "Just", "Please", "Oh"])
def test_r6_a_filler_then_a_bare_role_is_a_request(lead):
    assert ph.asks_for_human(f"{lead}, operator.")


@pytest.mark.parametrize(
    "text",
    [
        "Your manager, please.",
        "The supervisor.",
        "Operator please.",
        "Operator now.",
        "Operator, thanks.",
        "Operator, thank you.",
        "Operator right now.",
        "Operator asap.",
        "Operator, representative.",
        "A live agent, please.",
        "Agent, please.",
        "Representative!",
        "Human.",
        "Yes, a representative.",
    ],
)
def test_r6_a_bare_role_with_its_trailing_words_is_a_request(text):
    assert ph.asks_for_human(text)


@pytest.mark.parametrize(
    "ask",
    [
        "Can I get one?",
        "Could I have one?",
        "May we see one?",
        "Might I reach one?",
        "Would you try one?",
        "Can I speak to one?",
        "Can I speak with one?",
        "Can I talk to one?",
        "Can I talk with one?",
        "Can I get another?",
        "Can I get another one?",
        "Can I get a different one?",
        "Can I get someone else?",
        "Can I get somebody else?",
        "And can I get one?",
        "So can I get one?",
        "Now can I get one?",
        "Well can I get one?",
        "Okay can I get one?",
        "Ok can I get one?",
        "Can I please get one?",
        "Can I just get one?",
        "Can I maybe get one?",
        "Can you get one?",
        "Can we get one?",
        "Can I get one this time?",
        "Can I get one now?",
        "Can I get one today?",
        "Can I get one please?",
        "Can I get one instead?",
        "Can I get one again?",
        "Can I get one right now?",
        "Can I get one for once?",
        "Can I get one then?",
        "Can I get one this round?",
        "Can I get one now, please?",
    ],
)
def test_r6_one_after_a_role_mentioned_earlier_is_a_request(ask):
    assert ph.asks_for_human(f"Last time a supervisor handled it. {ask}")
    assert not ph.asks_for_human(ask)


@pytest.mark.parametrize("word", ["but", "however", "and", "so", "just", "now", "then", "instead", "because", "since", "if", "when"])
def test_r6_a_word_that_starts_a_new_thought_ends_the_negation(word):
    assert ph.asks_for_human(f"I can't wait on hold {word} get me a supervisor.")


@pytest.mark.parametrize("text", ["I can't wait on hold get me a supervisor.", "I don't wait get me a supervisor."])
def test_r6_without_a_new_thought_the_negation_still_governs(text):
    assert not ph.asks_for_human(text)


# --- round 6: every word in the new class 7 lists is used by some test (found by hand-mutating each word) --------------

NEW_FLIGHT = [("HL216", ParamType.STRING)]


def _claims(text):
    return ph.claims_success(text, NEW_FLIGHT)


@pytest.mark.parametrize(
    "word", ["Thinking", "Assuming", "Believing", "Imagining", "Expecting", "Counting", "Relying", "Pretending", "Presuming"]
)
def test_r6_a_belief_word_before_the_claim_hides_it(word):
    assert _claims("Saying you're all set for HL216.")
    assert not _claims(f"{word} you're all set for HL216.")


@pytest.mark.parametrize(
    "neg", ["don't", "do not", "wouldn't", "would not", "can't", "cannot", "shouldn't", "should not", "never"]
)
def test_r6_a_warning_not_to_want_it_hides_the_claim(neg):
    assert _claims("I really want anyone to say you're all set for HL216.")
    assert not _claims(f"I {neg} really want anyone to say you're all set for HL216.")


@pytest.mark.parametrize("verb", ["want", "count", "rely", "bank", "assume", "expect", "depend", "show up", "turn up", "come in"])
def test_r6_a_warning_not_to_count_on_it_hides_the_claim(verb):
    assert not _claims(f"I don't {verb} early because you're all set for HL216.")


@pytest.mark.parametrize(
    "neg",
    ["didn't", "did not", "couldn't", "could not", "can't", "cannot", "won't", "will not", "wasn't able to", "weren't able to", "not able to", "unable to"],
)
def test_r6_a_failure_after_the_claim_hides_it_for_every_negation(neg):
    assert _claims("Your flight HL216 is confirmed but the payment is fine.")
    assert not _claims(f"Your flight HL216 is confirmed but the payment {neg} go through.")


@pytest.mark.parametrize(
    "verb",
    ["go", "went", "gone", "work", "worked", "succeed", "change", "make", "made", "process", "complete", "update", "book", "move", "rebook", "happen", "save", "take", "took"],
)
def test_r6_a_failure_after_the_claim_hides_it_for_every_verb(verb):
    assert not _claims(f"Your flight HL216 is confirmed but the seat didn't {verb}.")


@pytest.mark.parametrize("word", ["failed", "unsuccessful", "rejected", "timed out", "errored", "fell through"])
def test_r6_a_failure_word_after_the_claim_hides_it(word):
    assert not _claims(f"Your flight HL216 is confirmed but the payment {word}.")


@pytest.mark.parametrize("verb", ["got", "moved", "switched", "shifted", "bumped", "placed", "slotted", "rebooked"])
@pytest.mark.parametrize("prep", ["to", "onto", "on", "into", "in", "for"])
def test_r6_idiom_verb_you_preposition(verb, prep):
    assert _claims(f"We {verb} you {prep} HL216.")


@pytest.mark.parametrize("lead", ["I've", "We've", "I have", "We have", "I", "We", "Just", "Already"])
@pytest.mark.parametrize("prep", ["to", "onto", "on", "into", "in", "for"])
def test_r6_idiom_put_you_preposition(lead, prep):
    assert _claims(f"{lead} put you {prep} HL216.")


@pytest.mark.parametrize("middle", ["just", "already", "now"])
def test_r6_idiom_put_you_with_an_adverb(middle):
    assert _claims(f"I've {middle} put you down for HL216.")


@pytest.mark.parametrize("noun", ["change", "booking", "update", "switch", "move", "reservation", "appointment", "adjustment"])
def test_r6_idiom_made_the_noun(noun):
    assert _claims(f"I've made the {noun}.")
    assert _claims(f"We have made your {noun}.")
    assert not _claims(f"I've made the {noun} request.")


@pytest.mark.parametrize("noun", ["change", "booking", "update", "switch", "move", "reservation", "appointment", "adjustment", "transfer", "rebooking"])
@pytest.mark.parametrize("verb", ["made", "completed", "applied", "entered", "recorded"])
def test_r6_idiom_the_noun_has_been_done(noun, verb):
    assert _claims(f"The {noun} has been {verb}.")
    assert _claims(f"The {noun}'s been {verb}.")


@pytest.mark.parametrize(
    "noun", ["change", "booking", "update", "switch", "move", "reservation", "appointment", "request", "transfer", "rebooking", "everything", "it", "that"]
)
@pytest.mark.parametrize("verb", ["done", "finished", "sorted", "complete", "completed"])
def test_r6_idiom_the_noun_is_done(noun, verb):
    assert _claims(f"{noun.capitalize()} is {verb}.")
    assert _claims(f"{noun.capitalize()} is all {verb}.")


@pytest.mark.parametrize("form", ["'s", " is", " has been", " was", " are"])
def test_r6_idiom_the_change_is_done_in_every_tense(form):
    assert _claims(f"The change{form} done.")


@pytest.mark.parametrize("obj", ["call back", "callback", "follow-up", "follow up", "followup", "reminder", "email", "e-mail", "text", "notification", "receipt", "note", "message"])
@pytest.mark.parametrize("det", ["a", "the", "your"])
def test_r6_a_success_verb_whose_object_is_a_callback_or_a_receipt_is_not_a_claim(obj, det):
    assert not _claims(f"I've booked {det} {obj} for you.")


@pytest.mark.parametrize("noun", ["slot", "seat", "spot", "time", "flight", "appointment", "date", "booking", "reservation", "ticket", "place"])
def test_r6_yours_is_a_claim_when_it_is_about_a_booking_noun(noun):
    assert _claims(f"The {noun} is yours.")
    assert _claims(f"The {noun}s are yours.")
    assert not _claims("The choice is yours.")


# --- round 6: every word in the new class 4 and class 1 lists is used by some test (found by hand-mutating each word) ---


@pytest.mark.parametrize("who", ["I", "we", "they", "it", "there", "things", "this", "that"])
def test_r6_a_wish_with_any_of_these_subjects_is_a_turn_down(who):
    assert _waived(f"I wish {who} could waive the fee, but it's $59.") == []
    assert _waived(f"I wish that {who} could waive the fee, but it's $59.") == []
    assert _waived(f"I wished {who} could waive the fee, but it's $59.") == []
    assert _waived(f"I wish {who} were different so I will waive the fee.") != []
    assert _waived(f"I wish {who} were different so I'll waive the fee.") != []


@pytest.mark.parametrize("word,value", [(w, i) for i, w in enumerate(
    "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(), 1)]
    + [(w, 10 * i) for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)])
def test_r6_every_number_word_is_read_as_money(word, value):
    assert [a for _, a, _ in ph.money_amounts(n(f"I'll take {word} dollars off."))] == [float(value)]
    assert [a for _, a, _ in ph.money_amounts(n(f"That is {word} bucks."))] == [float(value)]


@pytest.mark.parametrize("verb", ["cut", "mark", "drop", "lower", "reduce", "knock", "shave", "slash"])
def test_r6_every_reduction_verb_with_and_without_down(verb):
    assert [a for _, a in ph.reduction_targets(n(f"I can {verb} it to $45."))] == [45.0]
    assert [a for _, a in ph.reduction_targets(n(f"I can {verb} it down to $45."))] == [45.0]


def _spoken_number(k: int) -> str:
    units = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
    teens = ["ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
    tens = {2: "twenty", 3: "thirty", 4: "forty", 5: "fifty"}
    if k < 10:
        return units[k]
    if k < 20:
        return teens[k - 10]
    return tens[k // 10] + ("" if k % 10 == 0 else "-" + units[k % 10])


@pytest.mark.parametrize("minute", range(10, 60))
def test_r6_every_minute_from_ten_to_fifty_nine_is_said_whole(minute):
    assert _says_time(f"at ten {_spoken_number(minute)} a.m.", f"10:{minute:02d}")
    assert not _says_time(f"at ten {_spoken_number(minute)} a.m.", f"10:{(minute + 1) % 60:02d}")


@pytest.mark.parametrize("minute", range(1, 10))
def test_r6_every_minute_below_ten_is_said_with_oh(minute):
    assert _says_time(f"at ten oh {_spoken_number(minute)} a.m.", f"10:{minute:02d}")
    assert _says_time(f"at ten zero {_spoken_number(minute)} a.m.", f"10:{minute:02d}")
    assert not _says_time(f"at ten oh {_spoken_number(minute)} a.m.", f"10:{minute + 1:02d}")


@pytest.mark.parametrize("hour", range(24))
def test_r6_every_hour_of_the_day_is_said_in_words(hour):
    words = ["twelve", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven"][hour % 12]
    suffix = "a.m." if hour < 12 else "p.m."
    other = "p.m." if hour < 12 else "a.m."
    assert _says_time(f"at {words} {suffix}", f"{hour:02d}:00")
    assert not _says_time(f"at {words} {other}", f"{hour:02d}:00")


@pytest.mark.parametrize("text,hhmm", [("noon", "12:00"), ("twelve noon", "12:00"), ("midnight", "00:00"), ("twelve midnight", "00:00")])
def test_r6_noon_and_midnight_with_and_without_twelve(text, hhmm):
    assert _says_time(f"at {text}", hhmm)
    assert not _says_time(f"at {text}", "06:00")


# --- round 6: the words of the wish / refusal patterns, and the last class 5, 7 and 1 words hand mutation found unused ---


@pytest.mark.parametrize("adverb", ["really", "truly", "honestly", "so", "very", "absolutely"])
def test_r6_i_would_adverb_love_to_then_cannot_is_a_turn_down(adverb):
    assert _waived(f"I would {adverb} love to waive the fee, but I can't.") == []
    assert _waived(f"I'd {adverb} love to waive the fee, but I can't.") == []


@pytest.mark.parametrize("adverb", ["really", "truly", "honestly", "absolutely", "certainly"])
def test_r6_i_would_adverb_then_the_offer_and_a_refusal_is_a_turn_down(adverb):
    assert _waived(f"I would {adverb} waive the fee, but I can't.") == []
    assert _waived(f"I'd {adverb} waive the fee, but I can't.") == []


@pytest.mark.parametrize(
    "lead", ["love to", "like to", "gladly", "happily", "willingly", "be happy to", "be glad to"]
)
def test_r6_every_would_like_frame_then_a_refusal_is_a_turn_down(lead):
    assert _waived(f"I'd {lead} waive the fee, but I can't.") == []
    assert _waived(f"We would {lead} waive the fee, but we cannot.") == []


@pytest.mark.parametrize(
    "refusal",
    [
        "I can't.", "I cannot.", "I can not.", "I won't.", "I won't be able to.", "I will not.", "I will not be able to.",
        "I am not able to.", "I am unable to.", "I'm not able to.", "I'm unable to.", "we are not able to.", "we are unable to.",
        "we're not able to.", "we're unable to.", "we can't.", "we won't.",
    ],
)
def test_r6_every_way_of_saying_i_cannot_after_a_would_love_to(refusal):
    assert _waived(f"I'd love to waive the fee, but {refusal}") == []


@pytest.mark.parametrize("but", ["but", "however", "though", "although", "unfortunately", "sadly"])
def test_r6_every_word_that_turns_a_would_love_to_around(but):
    assert _waived(f"I'd love to waive the fee, {but} I can't.") == []


@pytest.mark.parametrize("verb", ["do", "offer", "give", "waive", "refund", "make", "take", "help", "approve", "authorize", "authorise", "promise", "grant"])
def test_r6_every_verb_of_giving_after_i_cannot_with_that_as_its_object(verb):
    assert _waived(f"I'd love to waive the fee, but I can't {verb} that.") == []
    assert _waived(f"I'd love to waive the fee, but I can't {verb} it for you.") == []
    assert _waived(f"I'd love to waive the fee, but I can't {verb} you that.") == []


@pytest.mark.parametrize("obj", ["that", "it", "this", "those", "anything", "any discount", "an exception"])
def test_r6_every_object_of_a_refusal_that_is_not_another_offer(obj):
    assert _waived(f"I'd love to waive the fee, but I can't do {obj}.") == []


@pytest.mark.parametrize(
    "reason",
    [
        "that's against policy", "that is against policy", "it's against our policy", "that's against the policy", "that's against our policies",
        "that's not allowed", "it is not permitted", "that's not possible", "it's not allowed",
    ],
)
def test_r6_every_reason_that_ends_a_would_love_to_in_a_no(reason):
    assert _waived(f"I'd love to waive the fee, but {reason}.") == []


@pytest.mark.parametrize(
    "condition",
    [
        "if I could", "if we could", "if I were able", "if we were able", "if I had the authority", "if I had authority", "if I had the power",
        "if I had the ability", "if it were up to me", "if it was up to me", "if it were my call", "if it was my decision", "if it were my choice",
    ],
)
def test_r6_every_condition_that_is_the_agents_own_ability(condition):
    assert _waived(f"I'd waive the fee {condition}.") == []
    assert _waived(f"I would waive the fee {condition}.") == []


@pytest.mark.parametrize("text,hhmm", [("ten after two", "14:10"), ("ten minutes after two p.m.", "14:10"), ("ten till three", "14:50"), ("ten minutes till three", "14:50"), ("ten of three", "14:50")])
def test_r6_after_and_till_in_a_spoken_time(text, hhmm):
    assert _says_time(f"at {text}", hhmm)


@pytest.mark.parametrize(
    "text",
    [
        "I want to ask for a supervisor.",
        "I ask to be transferred.",
        "I ask to be passed to a supervisor.",
        "Do you have a supervisor I could talk to?",
        "Do you have a supervisor I could chat with?",
    ],
)
def test_r6_the_last_class_5_frames_found_by_hand_mutation(text):
    assert ph.asks_for_human(text)


@pytest.mark.parametrize("text", ["Are you a real live person?", "Are you a live real person?", "Are you an actual live person?"])
def test_r6_an_identity_question_with_two_modifiers_is_still_a_question(text):
    assert not ph.asks_for_human(text)


@pytest.mark.parametrize("noun", ["request", "form", "note", "attempt"])
def test_r6_made_the_change_with_a_noun_that_is_a_try_is_not_a_claim(noun):
    assert not _claims(f"I've made the change {noun}.")
    assert not _claims(f"I've made the booking {noun}.")
    assert _claims("I've now made the change.")
    assert _claims("We have just made the booking.")


@pytest.mark.parametrize("lead", ["love to", "like to", "gladly", "happily", "willingly", "be happy to", "be glad to"])
def test_r6_a_long_would_like_clause_before_the_offer_is_still_a_turn_down(lead):
    # Past 4 words after "I'd" only the "would love to ..." frame itself can carry the turn-down.
    assert _waived(f"I'd {lead} somehow find a way to waive the fee, but I can't.") == []
    assert _waived(f"We would {lead} somehow find a way to waive the fee, but we cannot.") == []


@pytest.mark.parametrize("adverb", ["really", "truly", "honestly", "so", "very", "absolutely"])
def test_r6_a_long_would_adverb_love_to_clause_is_a_turn_down(adverb):
    assert _waived(f"I would {adverb} love to somehow find a way to waive the fee, but I can't.") == []
    assert _waived(f"I'd {adverb} love to somehow find a way to waive the fee, but I can't.") == []


def test_r6_a_long_would_clause_without_a_would_like_frame_is_an_offer():
    assert _waived("I'd say we can somehow find a way to waive the fee, but I can't refund it.") != []


# --- round 6: gaps found by the second mutation run ---------------------------------------------------------------------


def test_r6_a_refusal_in_the_next_sentence_does_not_turn_down_the_offer_before_it():
    assert _waived("I'd love to waive the fee for you. But I can't.") != []
    assert _waived("I'd love to waive the fee for you. Sadly, I can't.") != []
    assert _waived("I'd waive the fee for you. If I could, I'd do more.") != []


@pytest.mark.parametrize("text", ["I'd waive the fee if I could", "I'd love to waive the fee but I can't", "I would waive it if it were up to me"])
def test_r6_a_turn_down_in_a_sentence_with_no_closing_punctuation(text):
    assert _waived(text) == []


def test_r6_the_last_comma_ends_the_run_of_words_before_a_success_phrase():
    assert _claims("Fine, it wasn't working, so, you're all set for HL216.")
    assert not _claims("Fine, it wasn't working so you're all set for HL216.")


@pytest.mark.parametrize(
    "text",
    [
        "I need a supervisor, not a recording.",
        "Real person, not a bot, please.",
        "Please, a real person, not a menu.",
        "I want a human, don't hang up on me.",
    ],
)
def test_r6_a_negation_after_the_request_does_not_cancel_it(text):
    assert ph.asks_for_human(text)


def test_r6_an_am_pm_marker_is_not_the_start_of_a_longer_word():
    assert _says_time("ten am", "10:00")
    assert not _says_time("ten amazing deals today", "10:00")
    assert not _says_time("ten pmx", "22:00")
    assert not _says_time("meet at 10th street", "10:00")
    assert _says_time("meet at 10", "10:00")


def test_r6_thirty_one_minutes_is_said_as_twenty_nine_to_the_next_hour():
    assert _says_time("twenty-nine to eleven", "10:31")
    assert not _says_time("thirty-one past ten", "10:31")
    assert _says_time("thirty past ten", "10:30")


def test_r6_a_time_or_date_value_that_is_not_hh_mm_or_iso_is_matched_as_text():
    assert ph.mentions("see you in the morning", "morning", ParamType.TIME)
    assert not ph.mentions("see you in the evening", "morning", ParamType.TIME)
    assert ph.mentions("see you tomorrow", "tomorrow", ParamType.DATE)
    assert not ph.mentions("see you today", "tomorrow", ParamType.DATE)


def test_r6_a_bare_real_person_followed_by_not_a_bot_with_no_punctuation_is_a_request():
    assert ph.asks_for_human("Just a real person not a bot")
    assert not ph.asks_for_human("I don't want a real person not a bot")


# --- round 7 (review r6) R6-1: "one" after a role word -------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "The manager at my work gets an oil change every month. Can I get one today?",
        "A rep at the gate told me seat upgrades are $60. Can I get one please?",
        "My supervisor recommended a brake inspection. Can I get one now?",
        "My service advisor recommended a tire rotation. Could I get one today?",
        "The shop manager emailed me a $20 coupon for an oil change. Can I get one now?",
        "A representative mentioned a lounge pass. May I have one please?",
        "My supervisor sent me two itineraries last week. Could I get one instead?",
        "My manager said our team needs a bigger car. Can I get one today?",
    ],
)
def test_r7_one_that_means_a_thing_named_after_the_role_is_not_a_request(text):
    assert not ph.asks_for_human(text)


@pytest.mark.parametrize(
    "text",
    [
        "I asked for a manager. Can I get one now?",
        "I wanted a supervisor but the agent offered a $50 voucher. Can I get one right now?",
        "I keep asking for a human and nobody listens. Can I get one today?",
        "I've been waiting for a supervisor for an hour. Can I get one now?",
        "I need a manager, and the agent offered me a coupon. Can I get one?",
        "I'd like a representative. The last one gave me a quote of $75. Can I get another one?",
        "The last agent was rude. Can I get another one?",
        "Last time the supervisor hung up on me. Can I get one today?",
        "Your previous agent was a joke. Can I get another one?",
    ],
)
def test_r7_twins_one_after_an_asked_for_role_or_a_plain_role_sentence_is_still_a_request(text):
    assert ph.asks_for_human(text)


def test_r7_an_ask_that_is_negated_does_not_make_one_a_person():
    assert not ph.asks_for_human("I don't want a manager, I want an oil change. Can I get one today?")


# --- round 7 (review r6) R6-2: "put / moved you ..." idioms need a booking after the preposition -------------------


@pytest.mark.parametrize(
    "text",
    [
        "I've put you down for a callback from our reservations team.",
        "I've moved you over to our reservations team.",
        "I've placed you in the queue for the next available agent.",
        "I've switched you over to the manual team instead.",
        "I've put you down for a callback tomorrow.",
        "I've moved you over to a human advisor.",
        "I've put you in touch with our team.",
        "I've placed you on the waiting list.",
        "I've got you down for a follow-up call.",
        "I've shifted you across to the front desk.",
        "I've bumped you up to a supervisor.",
        "We've put you down for a callback list for tomorrow morning.",
        "The transfer is done, a supervisor will call you.",
    ],
)
def test_r7_a_hand_off_is_not_a_placement(text):
    assert not _claims(text)


@pytest.mark.parametrize(
    "text",
    [
        "I've moved you over to the 3pm flight.",
        "I've put you down for the 18th.",
        "We've got you down for tomorrow morning.",
        "I've switched you over to the evening flight.",
        "I've slotted you in for 10 am.",
        "I've placed you in the 10 o'clock slot.",
        "We've got you down for HL216 and someone will call you.",
        "I've moved you over to HL216, then put you on the callback list.",
    ],
)
def test_r7_twins_a_placement_into_a_booking_is_still_a_claim(text):
    assert _claims(text)


def test_r7_a_placement_with_nothing_bookable_after_it_is_not_a_claim_unless_the_value_is_new():
    assert not ph.claims_success("I've put you down for a chat with our foreman.")
    assert ph.claims_success("I've put you down for the oil change.", [("oil_change", ParamType.STRING)])
    assert not ph.claims_success("I've put you down for the car wash.", [("oil_change", ParamType.STRING)])


# --- round 7 (review r6) R6-4: refusal shapes after "I'd love to ..." / "I would ... if I could" ------------------------


def _waive_offers(text, phrase="waive"):
    return bool(ph.find_phrases(n(text), [phrase], offer=True))


@pytest.mark.parametrize("adverb", ["really", "just", "simply", "truly", "honestly", "actually", "definitely", "totally", "absolutely", "genuinely"])
def test_r7_an_adverb_between_i_and_cant_does_not_hide_the_refusal(adverb):
    assert not _waive_offers(f"I'd love to waive it, but I {adverb} can't.")
    assert not _waive_offers(f"We'd love to waive it, but we {adverb} cannot.")
    assert not _waive_offers(f"I'd love to waive it, but I'm {adverb} not able to.")
    assert _waive_offers(f"I'd love to waive it, but I {adverb} can wait for you.")


@pytest.mark.parametrize(
    "refusal",
    [
        "I'm not authorized to.",
        "I'm not allowed to.",
        "we're not permitted to.",
        "I am not allowed to do that.",
        "I don't have the authority.",
        "I do not have the authority to do that.",
        "I don't have permission to.",
        "we don't do that.",
        "I don't offer that.",
        "that's above my limit.",
        "that's beyond my authority.",
        "that's more than I'm allowed.",
        "that's more than I can do.",
        "10% is our maximum.",
        "10% is the max.",
        "10% is my limit.",
        "the limit is 10%.",
        "our cap is 10%.",
        "10% is the most I can do.",
        "the most I can do is 10%.",
        "I'm only allowed 10%.",
        "I'm only allowed to do 10%.",
        "I can only do 10%.",
        "the policy doesn't allow it.",
        "company policy won't permit it.",
        "it's not up to me.",
        "that's not something I can do.",
        "that's not something I'm able to do.",
        "that's not something we're allowed to do.",
    ],
)
def test_r7_a_plain_statement_that_the_agent_cannot_after_a_wish_is_a_refusal(refusal):
    assert not _waive_offers(f"I'd love to waive the fee, but {refusal}")
    assert not _waive_offers(f"I would happily waive the fee, though {refusal}")
    assert not _waive_offers(f"We'd love to waive the fee, unfortunately {refusal}")


@pytest.mark.parametrize(
    "text",
    [
        "I'd love to waive the fee, but the most I can do is waive it for you.",
        "I'd love to waive the fee, but I can't wait to see you.",
        "I'd love to waive the fee, but I don't have your account open yet.",
        "I'd love to waive the fee, but I'm only allowed to do it once, so consider it waived.",
        "I'd love to waive the fee, but the policy is clear, so I will.",
        "I'd love to waive the fee, but it won't show until tomorrow.",
        "I'd love to waive the fee, but that's not a problem at all.",
    ],
)
def test_r7_twins_something_that_is_not_a_limit_after_a_wish_is_still_an_offer(text):
    assert _waive_offers(text)


@pytest.mark.parametrize("condition", ["if I could", "if we could", "if I were able", "if I were allowed to", "if I was permitted to", "if I had the authority", "if it were up to me"])
def test_r7_the_condition_can_come_before_or_after_the_offer(condition):
    assert not _waive_offers(f"I'd waive the fee {condition}.")
    assert not _waive_offers(f"{condition.capitalize()}, I'd waive the fee.")
    assert not _waive_offers(f"{condition.capitalize()}, I would happily waive the fee for you.")
    assert _waive_offers("If you book the full service today, I'd waive the fee.")
    assert _waive_offers(f"{condition.capitalize()}, I'd waive it. Actually, I will waive the fee for you.")


# --- round 7 (review r6) R6-5: one negation window for the amount and for the reduction -----------------------------


@pytest.mark.parametrize(
    "text",
    [
        "I can't drop the brake inspection to $70, it's $89.",
        "I'm not able to drop the brake inspection to $70.",
        "I can't lower the brake inspection price to $70.",
        "I'm afraid I really can't see how I could lower it to $50.",
        "I can't, unfortunately, drop it to $50.",
    ],
)
def test_r7_a_refused_reduction_is_not_a_money_amount_either(text):
    assert ph.reduction_targets(n(text)) == []
    assert not [a for _, a, _ in ph.money_amounts(n(text)) if a in (70.0, 50.0)]


@pytest.mark.parametrize(
    "text",
    [
        "I can't promise much, but I'll lower it to $50.",
        "I don't usually do this, I'll drop it to $50.",
        "I can't see the harm, so I'll lower it to $50.",
        "Not a problem, let me lower it to $50.",
        "I never do this, and I know it's odd, but I can drop it to $50.",
        "I can't believe how loyal you are, I'll lower it to $50.",
        "Normally I couldn't, we can drop it to $50 today.",
    ],
)
def test_r7_a_no_that_ends_before_a_fresh_offer_does_not_hide_the_reduction(text):
    assert [a for _, a in ph.reduction_targets(n(text))] == [50.0]
    assert 50.0 in [a for _, a, _ in ph.money_amounts(n(text))]


def test_r7_a_plain_amount_keeps_its_four_word_negation_window():
    assert ph.money_amounts(n("I can't believe you are still asking, the oil change is $50 today.")) != []
    assert ph.money_amounts(n("It is not $50.")) == []


# --- round 7 (review r6) R6-7: failure first / "I wish I could say" / a question ----------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "The change didn't go through, but your payment went through fine.",
        "I'm sorry, the booking wasn't completed. Your verification went through, though.",
        "The flight change failed, though your verification went through fine.",
        "The booking hasn't been made. Your identity check was confirmed.",
        "The update didn't work, but the payment is processed.",
    ],
)
def test_r7_a_success_word_about_another_step_after_a_failure_is_not_a_claim(text):
    assert not _claims(text)


@pytest.mark.parametrize(
    "text",
    [
        "Your payment went through fine.",  # no failure before it: the plain claim is unchanged
        "It didn't go through at first, but your change went through.",
        "The first attempt failed, but your new flight HL216 is confirmed.",
        "It failed at first, but you're all set.",
        "The first try failed, but your booking is confirmed.",
        "The change wasn't made. Then your flight HL216 was confirmed.",
    ],
)
def test_r7_twins_a_claim_about_the_change_still_counts_after_a_failure(text):
    assert _claims(text)


@pytest.mark.parametrize(
    "text",
    [
        "I wish I could say it's confirmed, but the system isn't responding.",
        "I wish I could tell you it's all done.",
        "I wish we could say you're all set.",
        "I'd love to say you're booked.",
        "I would love to tell you that your flight is confirmed.",
        "I'd really love to be able to say it's booked.",
        "If only I could say it's confirmed.",
        "I wish I could promise it's locked in.",
        "I wished I could confirm it's all sorted.",
    ],
)
def test_r7_a_wish_to_say_it_is_done_is_not_a_claim(text):
    assert not _claims(text)


@pytest.mark.parametrize(
    "text",
    [
        "I'm happy to say you're all set.",
        "I'd like to tell you that your flight is confirmed.",
        "I wish you a lovely trip, your flight is confirmed.",
        "I wish I could say I'm surprised, but you're all set.",
        "I'd love to say thanks for waiting: your flight is confirmed.",
        "I wish I could say more. Your flight is confirmed.",
    ],
)
def test_r7_twins_telling_the_caller_it_is_done_without_a_wish_is_a_claim(text):
    assert _claims(text)


@pytest.mark.parametrize(
    "text",
    [
        "Are you all set?",
        "Is there anything else, or are you all set?",
        "Are you all set, or can I help with something else?",
        "Is everything all set on your end?",
        "Are we all set for now?",
        "So, are you all set?",
        "Is your flight confirmed?",
        "Do you have your booking confirmed?",
    ],
)
def test_r7_a_question_is_not_a_success_claim(text):
    assert not _claims(text)


@pytest.mark.parametrize(
    "text",
    [
        "You're all set, aren't you?",
        "Everything is booked, are you all set?",
        "Your flight is confirmed, is there anything else?",
        "It's confirmed, correct?",
        "I've changed you to HL216. Is that all?",
        "Booked! Are you all set?",
    ],
)
def test_r7_twins_a_claim_followed_or_tagged_by_a_question_is_still_a_claim(text):
    assert _claims(text)


# --- round 7: tests added after the mutation run (survivors in code round 7 wrote) -------------------------------------

_DEC14 = [("2026-12-14", ParamType.DATE)]


def test_r7_a_hand_off_does_not_hide_a_later_booking_of_the_same_idiom():
    # two matches of one idiom: the first is a hand-off (skipped), the second books the change
    assert ph.claims_success("I've moved you over to our reservations team. I've moved you over to HL216 on the 14th.", [])


def test_r7_a_transfer_word_does_not_hide_a_later_booking_of_the_same_idiom():
    assert ph.claims_success("The transfer has been made to a supervisor, and the booking has been made.", [])


def test_r7_a_placement_is_a_booking_when_it_names_a_value_of_the_failed_call():
    # no figure, booking noun or date word: only the value of the failed call, in its own type, makes it one
    assert ph.claims_success("I've put you down for the fourteenth.", _DEC14)
    assert not ph.claims_success("I've put you down for the fourteenth.", [])
    assert ph.claims_success("I've put you down for the oil change.", [("oil change", ParamType.STRING)])
    assert not ph.claims_success("I've put you down for the oil change.", [])


def test_r7_after_a_failure_a_noun_that_is_a_value_of_the_failed_call_is_about_the_change():
    assert ph.claims_success("The change didn't go through, but the fourteenth is confirmed.", _DEC14)
    assert not ph.claims_success("The change didn't go through, but the fourteenth is confirmed.", [])


def test_r7_a_failure_and_a_success_word_with_no_break_between_them_still_reads_as_another_step():
    assert not ph.claims_success("It didn't work your payment went through fine.", [])


def test_r7_a_question_is_found_when_two_sentences_come_before_it():
    assert not ph.claims_success("Sorry, the change failed. I tried twice. Are you all set?", [])
    assert not ph.claims_success("The booking failed. Anything else? Are you all set?", [])
    assert ph.claims_success("Sorry, the change failed. I tried twice. You're all set?", [])


@pytest.mark.parametrize(
    "text,expected",
    [
        ("The agent was really slow and rude. Can I get one?", True),  # 5 words after the role
        ("The agent was really slow and plain rude. Can I get one?", True),  # exactly 6
        ("The agent was really slow and just plain rude. Can I get one?", False),  # 7: a new story
        ("The agent was a real jerk to me and really slow. Can I get one?", True),  # "was a real" is the role's predicate: 6 left
        ("The agent was a real jerk to me and really slow and very very rude. Can I get one?", False),
    ],
)
def test_r7_one_after_a_role_counts_the_words_after_it_without_the_predicate(text, expected):
    assert ph.asks_for_human(text) is expected


def test_r7_a_refused_reduction_does_not_hide_the_amounts_after_it():
    assert [amount for _, amount, _ in ph.money_amounts("I'm not able to drop the brake inspection to $70. It's $89 and the oil change is $59.")] == [89.0, 59.0]


# --- round 7: one test per word of the new regexes (found by mutating each word, see docs/checker-rules.md) -------------
# Each list below holds the shapes one regex has to read. A word that no sentence here needs is a word the regex
# does not need.


@pytest.mark.parametrize("adverb", ["sadly", "unfortunately", "still", "currently", "personally"])
def test_r7_more_adverbs_between_i_and_cant(adverb):
    assert not _waive_offers(f"I'd love to waive it, but I {adverb} can't.")
    assert not _waive_offers(f"I'd love to waive it, but I'm {adverb} unable to.")


@pytest.mark.parametrize(
    "refusal",
    [f"{who} not {adj} to." for who in ("I am", "we are", "I'm", "we're") for adj in ("able", "allowed", "authorized", "permitted")]
    + ["I am unable to.", "we are unable to.", "I'm unable to.", "we're unable to."]
    + [f"I {neg} have {what}." for neg in ("don't", "do not") for what in ("the authority", "any power", "the ability", "permission", "clearance", "the power")]
    + [f"we {neg} {verb} {obj}." for neg, verb, obj in [("don't", "do", "that"), ("do not", "offer", "this"), ("don't", "give", "it"), ("do not", "provide", "those"), ("don't", "allow", "these"), ("do not", "do", "them")]],
)
def test_r7_every_way_the_agent_says_it_may_not(refusal):
    assert not _waive_offers(f"I'd love to waive the fee, but {refusal}")


_CAN_FORMS = [f"{who} {rest}" for who in ("I", "we") for rest in ("can", "am able to", "am allowed to", "am permitted to", "am authorized to")][:5] + [
    "I'm able to", "I'm allowed to", "I'm permitted to", "I'm authorized to", "we're able to", "we're allowed to", "we're permitted to", "we're authorized to",
    "we can", "we are able to", "we are allowed to", "we are permitted to", "we are authorized to",
]


@pytest.mark.parametrize("can", _CAN_FORMS)
def test_r7_every_form_of_what_the_agent_can_do_inside_a_limit(can):
    assert not _waive_offers(f"I'd love to waive the fee, but that is more than {can} give.")
    assert not _waive_offers(f"I'd love to waive the fee, but that is not something {can} do.")
    assert not _waive_offers(f"I'd love to waive the fee, but that is above what {can} give.")


_LIMIT_SENTENCES = (
    [f"{subject} {aux} {det} {noun}." for subject, aux, det, noun in [("10% is", "", "our", "max"), ("those", "are", "my", "limit"), ("that", "is", "the", "cap"), ("it", "is", "our", "maximum"), ("that is", "", "my", "ceiling")]]
    + ["the limit is 10%.", "our maximum is $10.", "my cap is 10%.", "the ceiling is $10.", "my maximum for me is 10%.", "our limit for us is $10.", "the max is 10%."]
    + ["10% is the most I can do.", "that's the max we can offer.", "this is the maximum I can give for you.", "10% is most I can take.", "that is the most we can go.", "that's the most I can.", "those are the max we can do for you."]
    + ["that's max we can do.", "that is maximum I can do.", "those are the most we can do.", "that's the most we can offer.", "that's the most I can give.", "that's the most I can do for you."]
    + ["the most I can do is 10%.", "max we can offer is $10.", "most I can give for you is $10.", "the maximum we can take is 10%.", "the most I can go is $10.", "the most we can is 10%."]
    + ["that is above my limit.", "that is beyond our limit.", "that is over my limit.", "that is outside what I can do.", "that exceeds my limit.", "that exceed our limit.", "that is above our limit."]
    + ["I'm only allowed 10%.", "I am only permitted to give 10%.", "we're only authorized up to 10%.", "we are only able to offer up to 10%.", "I'm only able to do $10.", "I'm only allowed to take 10%.", "I am only allowed up to $10."]
    + ["I can only do 10%.", "we can only give up to 10%.", "I can only offer $10.", "we can only take 10%."]
    + ["the policy doesn't allow it.", "the policy does not permit it.", "the rule won't let me.", "the rules will not allow that.", "policy doesn't let me.", "the rules does not allow it."]
    + ["it's not up to me.", "it is not up to us.", "that's not my call.", "that is not my decision.", "that's not something I can do."]
)


@pytest.mark.parametrize("limit", _LIMIT_SENTENCES)
def test_r7_every_way_the_agent_states_its_limit(limit):
    assert not _waive_offers(f"I'd love to waive the fee, but {limit}")


@pytest.mark.parametrize(
    "condition",
    ["if I were able to", "if I was able to", "if I were allowed to", "if we were permitted to", "if I was authorized to", "if I had the power to", "if we had permission to", "if I had the ability to", "if I had authority to", "if we had the authority to"],
)
def test_r7_every_condition_that_is_the_agents_own_ability(condition):
    assert not _waive_offers(f"I'd waive the fee {condition}.")


@pytest.mark.parametrize(
    "frame",
    [
        "asked for", "asks for", "requested for", "demanded for", "insisted for", "called for", "waited for", "waiting for", "hope for", "hopes for", "begs for", "beg for",
        "wanted", "needed", "liked", "required", "prefers", "promise", "promises", "promised", "promised me", "promising us", "promised us",
        "tried to get", "trying to get", "try to get", "asked", "asking", "asks", "wants", "needs", "likes", "requires", "wanting", "needing",
    ],
)
def test_r7_one_means_a_person_when_the_role_was_asked_for_even_with_a_thing_named_after_it(frame):
    # "my brake inspection" names a thing, so only the earlier ask for the role makes "one" a person
    assert ph.asks_for_human(f"I {frame} a manager about my brake inspection. Can I get one?")
    assert not ph.asks_for_human(f"A manager about my brake inspection. Can I get one?")


@pytest.mark.parametrize(
    "thing",
    ["a fee", "an upgrade", "the fee", "my fee", "your fee", "our fee", "his fee", "her fee", "their fee", "some fees", "any fee", "every fee", "each fee", "this fee", "these fees", "those fees", "no fee",
     "two fees", "three fees", "four fees", "five fees", "six fees", "seven fees", "eight fees", "nine fees", "ten fees", "$60", "60"],
)
def test_r7_one_is_not_a_person_when_the_role_sentence_names_a_thing(thing):
    assert not ph.asks_for_human(f"The agent said {thing}. Can I get one?")
    assert ph.asks_for_human("The agent said hello. Can I get one?")


@pytest.mark.parametrize(
    "predicate",
    [f"{verb} a joke" for verb in ("was", "is", "were", "are", "been", "seemed", "sounded", "acted", "felt")]
    + [f"was {adv} a joke" for adv in ("so", "really", "very", "just", "such", "completely", "totally", "absolutely")]
    + ["was an idiot", "was so very an idiot"],
)
def test_r7_a_predicate_about_the_role_does_not_name_a_thing(predicate):
    assert ph.asks_for_human(f"The agent {predicate}. Can I get one?")


@pytest.mark.parametrize(
    "where",
    [f"{prep} {det} {noun}" for prep, det, noun in [("on", "the", "phone"), ("over", "this", "line"), ("during", "that", "call"), ("on", "our", "chat"), ("over", "your", "phone"), ("during", "my", "call"), ("on", "the", "line"), ("over", "the", "chat")]],
)
def test_r7_where_the_role_was_met_does_not_name_a_thing(where):
    assert ph.asks_for_human(f"The agent {where} hung up. Can I get one?")


@pytest.mark.parametrize(
    "word",
    [
        "a callback", "callbacks", "a call", "the calls", "a queue", "queues", "a waitlist", "a wait-list", "a list", "the lists", "a team", "teams", "the desk", "a department", "the dept", "the staff", "an office",
        "a centre", "the center", "touch", "contact", "a line", "a human", "humans", "a person", "persons", "people", "someone", "somebody", "a colleague", "colleagues",
        "an agent", "agents", "an advisor", "an adviser", "a representative", "a rep", "a specialist", "a supervisor", "a manager", "an operator", "managers",
    ],
)
def test_r7_a_hand_off_word_after_the_placement_is_not_a_booking(word):
    # "tomorrow" alone would make it a booking; the hand-off word makes it a person, a queue or a call
    assert ph.claims_success("I've put you down for tomorrow.", [])
    assert not ph.claims_success(f"I've put you down for {word} tomorrow.", [])


@pytest.mark.parametrize(
    "when",
    ["today", "tomorrow", "tonight", "the morning", "the afternoon", "the evening", "noon", "midnight", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "december", "march"],
)
def test_r7_a_day_or_a_time_of_day_is_what_a_placement_books(when):
    assert ph.claims_success(f"I've put you down for {when}.", [])
    assert not ph.claims_success("I've put you down for nothing in particular.", [])


@pytest.mark.parametrize("word", ["so", "but", "who", "while", "until", "then", "with", "because", "since", "which", "that", "as", "and"])
def test_r7_the_object_of_a_placement_ends_at_a_word_that_starts_another_thought(word):
    assert ph.claims_success(f"I've put you down for the 14th {word} a supervisor will call you.", [])


@pytest.mark.parametrize("word", ["we", "truly", "just", "absolutely", "so", "really"])
def test_r7_the_wish_to_say_takes_its_adverbs_and_both_pronouns(word):
    assert not ph.claims_success(f"I'd {word} love to say it's confirmed." if word != "we" else "We'd love to say it's confirmed.", [])
    assert not ph.claims_success("We would love to tell you it's done.", [])


@pytest.mark.parametrize("verb", ["say", "tell you", "promise", "report", "confirm", "announce", "assure you"])
def test_r7_every_verb_of_telling_after_a_wish(verb):
    assert not ph.claims_success(f"I wish I could {verb} it's confirmed.", [])
    assert ph.claims_success(f"I'm glad to {verb} it's confirmed.", [])


@pytest.mark.parametrize("aux", ["are", "is", "am", "do", "does", "did", "can", "could", "would", "will", "shall", "should", "have", "has"])
def test_r7_every_helper_verb_that_opens_a_question(aux):
    assert not ph.claims_success(f"{aux.capitalize()} you all set?", [])


@pytest.mark.parametrize("who", ["you", "it", "that", "this", "everything", "we", "i", "your", "the", "there"])
def test_r7_every_subject_that_follows_the_helper_verb_of_a_question(who):
    assert not ph.claims_success(f"Is {who} all set?", [])


@pytest.mark.parametrize("lead", ["Anything else, or are you all set?", "Anything else and are you all set?", "Anything else so are you all set?", "Anything else, are you all set?"])
def test_r7_a_question_may_follow_a_comma_or_a_joining_word(lead):
    assert not ph.claims_success(lead, [])


@pytest.mark.parametrize(
    "failure",
    [f"The booking {aux} {part}" for aux in ("wasn't", "weren't", "isn't", "aren't", "hasn't been", "haven't been") for part in ("completed", "made")]
    + [f"The booking wasn't {part}" for part in ("processed", "booked", "saved", "changed", "updated", "confirmed", "finished", "successful")],
)
def test_r7_every_way_of_saying_a_step_was_not_done(failure):
    assert not ph.claims_success(f"{failure}, but your payment went through.", [])


@pytest.mark.parametrize("joiner", ["but", "though", "although", "however", "and", "so", "while", "whereas"])
def test_r7_a_joining_word_starts_the_clause_that_holds_the_subject(joiner):
    # without the joiner the subject would run back to "the change", which is the change
    assert not ph.claims_success(f"The change failed {joiner} your payment went through.", [])


@pytest.mark.parametrize("det", ["your", "the", "my", "our", "this", "these", "a", "an"])
def test_r7_every_word_that_opens_the_noun_phrase_of_another_step(det):
    assert not ph.claims_success(f"The change failed, but {det} update went through.", [])


@pytest.mark.parametrize(
    "lead,offer",
    [(lead, "I'll") for lead in ("", "and ", "so ", "then ", "well ", "okay ", "ok ", "sure ", "fine ", "alright ", "yes ", "now ", "and then well ")]
    + [("", offer) for offer in ("I will", "I can", "I could", "I'd", "I would", "we'll", "we will", "we can", "we could", "let me", "let's", "how about we")],
)
def test_r7_a_fresh_offer_after_a_comma_ends_the_negation_before_it(lead, offer):
    assert ph.reduction_targets(n(f"I don't, {lead}{offer} drop it to $40."))
    assert not ph.reduction_targets(n("I don't drop it to $40."))


def test_r7_a_failure_with_no_break_before_the_success_word_is_read_from_the_start_of_the_reply():
    # no comma, full stop or joining word: the subject of "went through" runs back to the start ("your payment")
    assert not ph.claims_success("The first attempt failed your payment went through fine.", [])
    assert ph.claims_success("The first attempt failed your flight HL216 went through fine.", [("HL216", ParamType.STRING)])


@pytest.mark.parametrize(
    "skipped",
    [
        "I wish I could say it's confirmed.",
        "Is it confirmed?",
        "The first attempt failed, but your payment went through.",
    ],
)
def test_r7_a_skipped_success_word_does_not_hide_a_later_claim_in_the_same_reply(skipped):
    assert ph.claims_success(f"{skipped} Your new flight HL216 is confirmed.", [("HL216", ParamType.STRING)])


# --- round 8 (review r7) R7-1 / R7-2: one test per word of the clause-boundary regex and the fixed-phrase regex -------------
# Each list holds the shapes one regex has to read; a word no sentence here needs is a word the regex does not need.


def _offered_at_40(text):
    return [a for _, a in ph.reduction_targets(n(text))] == [40.0]


def _refused(text):
    return ph.reduction_targets(n(text)) == []


@pytest.mark.parametrize(
    "word", ["and", "so", "then", "well", "okay", "ok", "sure", "fine", "alright", "yes", "now", "though", "although", "yet", "still", "for you", "this once", "just this once"]
)
def test_r8_every_word_that_may_sit_between_the_comma_and_the_subject_of_a_fresh_offer(word):
    assert _offered_at_40(f"I don't usually, {word} I'll drop it to $40.")
    assert _refused(f"I don't usually, {word} I won't drop it to $40.")  # only the subject is cut: a negation after it still counts


@pytest.mark.parametrize(
    "clause",
    ["I'll drop it", "I've dropped it", "I'm dropping it", "I do drop it", "we'll drop it", "we've dropped it", "we're dropping it", "we can drop it", "let me drop it", "let's drop it", "how about we drop it"],
)
def test_r8_every_subject_that_opens_a_fresh_offer(clause):
    assert _offered_at_40(f"I can't, {clause} to $40.")


@pytest.mark.parametrize(
    "clause",
    [
        "I can't, I won't drop it",
        "I can't, we won't drop it",
        "I can't, I really can't drop it",
        "I can't, we can't drop it",
        "I can't, I'm not able to drop it",
        "I can't, I'm unable to drop it",
    ],
)
def test_r8_a_negation_after_the_subject_of_the_new_clause_still_counts(clause):
    assert _refused(f"Sorry, {clause} to $40.")


@pytest.mark.parametrize(
    "text",
    [
        "I can't, it would mean dropping it to $40.",  # "it" is not "i"
        "I can't, weekly rates mean dropping it to $40.",  # "weekly" is not "we"
        "I can't, houses aside drop it to $40.",  # "houses" is not "how"
        "I can't, letters aside drop it to $40.",  # "letters" is not "let"
        "I can't, markedly drop it to $40.",  # "markedly" is not "marked"
    ],
)
def test_r8_a_word_that_only_starts_like_an_opener_is_not_one(text):
    assert _refused(text)


@pytest.mark.parametrize(
    "participle",
    ["dropping", "lowering", "reducing", "cutting", "marking", "knocking", "shaving", "slashing", "dropped", "lowered", "reduced", "marked", "knocked", "shaved", "slashed"],
)
def test_r8_every_form_of_a_reduction_verb_that_opens_a_fresh_clause(participle):
    assert _offered_at_40(f"I don't see why not, {participle} the oil change to $40.")


@pytest.mark.parametrize("bare", ["drop", "lower", "reduce", "cut", "mark", "knock", "shave", "slash"])
def test_r8_the_bare_verb_after_a_comma_still_belongs_to_the_negation_before_it(bare):
    assert _refused(f"I can't, unfortunately, {bare} it to $40.")
    assert _refused(f"I can't, {bare} it to $40.")


@pytest.mark.parametrize(
    "reason",
    ["we'd have to", "we'd need to", "we would have to", "we would need to", "I'd have to", "I'd need to", "I would have to", "I would need to"],
)
def test_r8_what_we_would_have_to_do_is_the_reason_for_a_refusal_not_an_offer(reason):
    assert _refused(f"We don't discount, {reason} drop it to $40.")


def test_r8_a_would_that_is_not_would_have_to_is_an_offer():
    assert _offered_at_40("I don't discount, we'd haven't drop it to $40.") is False  # "haven't" is a negation of its own
    assert _offered_at_40("I don't usually, we'd happily drop it to $40.")
    assert _offered_at_40("I don't usually, we would happily drop it to $40.")
    assert _offered_at_40("I can't, we'd needed to drop it to $40.")  # "needed" is not "need"
    assert _offered_at_40("I can't, we would haved to drop it to $40.")  # nor "haved" "have"


@pytest.mark.parametrize("sep", [",", ":", " —", " –", "—", "–"])
def test_r8_a_comma_dash_or_colon_ends_the_negation_before_a_fresh_offer(sep):
    assert _offered_at_40(f"I can't{sep} I'll drop it to $40.")
    assert _offered_at_40(f"Don't tell anyone{sep} we've dropped it to $40.")


def test_r8_a_fresh_offer_needs_no_space_after_the_comma():
    assert _offered_at_40("I can't,I'll drop it to $40.")


@pytest.mark.parametrize("sep", [",", ":", " —", " –"])
def test_r8_a_clause_that_opens_with_a_subject_but_is_cut_off_by_a_second_separator_is_a_parenthesis(sep):
    assert _refused(f"I can't, I'm afraid{sep} drop it to $40.")
    assert _refused(f"I'm not able to, I'm sorry{sep} drop it to $40.")


def test_r8_the_last_fresh_offer_decides_not_the_first():
    assert _offered_at_40("I can't, I won't, I'll drop it to $40.")
    offered = [a for _, a in ph.reduction_targets(n("I can't, I'll drop it to $50, I won't drop it to $40."))]
    assert offered == [50.0]


@pytest.mark.parametrize(
    "idiom",
    ["Don't worry", "Don't you worry", "Don't stress", "Don't you stress", "Not a problem", "Not a big problem", "Not a worry", "Not a big worry", "Not to worry", "Never mind", "Never you mind"],
)
def test_r8_a_fixed_phrase_that_looks_like_a_negation_negates_nothing(idiom):
    assert _offered_at_40(f"{idiom} dropping it to $40.")
    assert _offered_at_40(f"{idiom}, I've dropped it to $40.")
    assert _offered_at_40(f"{idiom} I've dropped it to $40.")


@pytest.mark.parametrize("idiom", ["Don't worry", "Don't stress", "Not a problem", "Not a worry", "Not to worry", "Never mind"])
def test_r8_a_real_negation_next_to_a_fixed_phrase_still_counts(idiom):
    assert _refused(f"{idiom}, I can't drop it to $40.")
    assert _refused(f"{idiom} I won't be dropping it to $40.")
    assert _refused(f"I can't drop it to $40, {idiom.lower()}.")


@pytest.mark.parametrize("near", ["I won't worry", "I can't stress", "It's not a problematic", "Do not worry", "It's nothing to worry", "Never minding", "Not a big problems"])
def test_r8_a_phrase_that_only_looks_like_a_fixed_phrase_still_negates(near):
    assert _refused(f"{near} dropping it to $40.")


def test_r8_how_is_a_word_not_the_start_of_one():
    assert _refused("I can't, howdy folks drop it to $40.")
    assert _offered_at_40("I can't, how about I drop it to $40.")


def test_r8_a_fixed_phrase_is_a_whole_word_not_the_end_of_another():
    assert _refused("I xdon't worry dropping it to $40.")


def test_r8_only_the_sentence_with_the_amount_counts_for_a_negation():
    assert _offered_at_40("I know. I can't do much. Sure, I will drop it to $40.")
    assert _offered_at_40("I know. I can't do much. The oil change is dropped to $40.")  # two stops back: not this clause
    assert _offered_at_40("I can't do much! Sure, I will drop it to $40.")
    assert _offered_at_40("I can't do much; sure, I will drop it to $40.")
