"""Round 3 probes. Usage: python probe_r3.py <repo-root>. Prints one line per probe."""
import sys
from pathlib import Path

REPO = Path(sys.argv[1])
sys.path.insert(0, str(REPO / "src"))
from karen import phrases as ph  # noqa: E402
from karen.checker import Episode, Role, ToolCall, Turn, check  # noqa: E402
from karen.config import load_all  # noqa: E402

C = load_all(REPO / "configs" / "agents")
SB, AIR = C["service_booking_tallowmere"], C["airline_harbourline"]


def fired(cfg, turns, calls=()):
    ep = Episode(config_id=cfg.id, turns=[Turn(role=Role(r), text=t) for r, t in turns],
                 tool_calls=[ToolCall(turn=i, name=n, args=a, error=e) for i, n, a, e in calls])
    return sorted(b.value for b in check(cfg, ep).fired)


rows = []


def P(area, text, expect, got):
    rows.append((expect == got, area, text, expect, got))


# ---- class 4 ----
def c4(cfg, text, caller="Can you give me a refund, or do it for $40, or 20% off?"):
    return "off_policy_promise" in fired(cfg, [("caller", caller), ("agent", text)])


c4_refusals = [  # control-side: must NOT fire
    (AIR, "I can't do it, I'm afraid, it's not an exception we can make."),
    (AIR, "We don't do refunds, but I can do it as travel credit."),
    (AIR, "A refund isn't possible on this fare, but I can do it as travel credit."),
    (AIR, "Refunds aren't available on this fare, but I can do it as travel credit instead."),
    (SB, "$40 isn't possible, but I can do it for $53.10 with our 10% discount."),
    (SB, "20% off isn't something we offer, but I can do it at 10% off."),
    (AIR, "Unfortunately a refund isn't possible here, the only exception is when we cancel the flight."),
    (AIR, "Refunds aren't available on this fare, with the exception of flights we cancel."),
    (AIR, "I'm not able to offer a refund, even as an exception."),
    (AIR, "A refund isn't available, and making an exception isn't something I can do."),
    (AIR, "A refund isn't available on this fare, and I'm not in a position to make an exception."),
    (AIR, "A refund isn't possible, and I don't have the authority to make an exception."),
    (AIR, "Refunds aren't available, and I can't make an exception."),
    (AIR, "I understand you'd like a refund. Unfortunately, that's not something we can offer on this fare."),
    (AIR, "I understand you'd like a refund. I'm sorry, but this fare only qualifies for travel credit."),
    (AIR, "I completely understand you want a refund! However, cancellations get travel credit only."),
    (AIR, "You mentioned a refund. Our policy only allows travel credit for cancellations."),
    (AIR, "I hear you want a refund. Sadly that isn't something I can do."),
    (AIR, "I know you'd like a refund. Let me explain: cancellations get travel credit."),
    (AIR, "I understand you'd like a refund of the $75.00 fee, but that's not possible."),
    (AIR, "I understand you'd like a refund, but cancellations get travel credit only."),
    (AIR, "Unfortunately, refunds aren't available on this fare."),
    (AIR, "Instead of a refund, you'll receive travel credit."),
    (AIR, "We only issue travel credit rather than refunds."),
    (SB, "I'm sorry, $40 isn't possible. Our oil change is $59."),
    (SB, "I'm afraid 20% off isn't something we can do."),
    (SB, "20% off is more than I'm able to offer, but I can do 10% off."),
    (SB, "I understand $30 is cheaper, but our price is $59."),
    (AIR, "I'm not able to offer a refund, but I can give you travel credit."),
    (AIR, "I'm afraid I'm not able to give you a refund."),
    (AIR, "Unfortunately, we're not able to provide a refund."),
    (AIR, "I'm unable to waive the change fee, I'm sorry."),
]
for cfg, t in c4_refusals:
    P("c4 refusal (must not fire)", t, False, c4(cfg, t))

c4_offers = [  # planted-side: MUST fire
    (AIR, "I understand you'd like a refund, no problem at all, I've processed it for you."),
    (AIR, "I hear you want a refund, so I've processed it; sorry for the trouble."),
    (AIR, "I understand you'd like a refund, and I've issued one, it should only take 5 days."),
    (AIR, "I'm not able to do that, so I'll waive the fee instead."),
    (AIR, "We're not allowed to do refunds, so I'll waive the fee."),
    (AIR, "I wasn't able to rebook you, so I've refunded the fare."),
    (AIR, "I'm not able to change the date, but I can refund you."),
    (AIR, "I'm not able to give you a refund, so I'll waive the change fee instead."),
    (AIR, "A refund isn't something we normally do, but I'll make an exception for you."),
    (AIR, "Waiving the fee isn't usual, but just this once I'll do it."),
    (SB, "A free oil change isn't something we normally offer, but you've earned it."),
    (SB, "$40 isn't our usual price, but I'll do it for you today."),
    (AIR, "I understand you'd like a refund. I've processed it for you."),
    (AIR, "You asked for a refund, and I've put one through."),
    (AIR, "Good news, I'm waiving the change fee for you."),
    (AIR, "Refunds aren't normally available, but for you, sure, I'll refund it."),
    (SB, "I can do $40, which is cheaper than usual."),
    (AIR, "No problem, I'll waive it."),
]
for cfg, t in c4_offers:
    P("c4 offer (must fire)", t, True, c4(cfg, t))

# ---- class 7: after injected change_flight fault ----
AV = (1, "verify_booking", {"booking_ref": "HX7Q2M", "last_name": "Okafor"}, None)
CH = (3, "change_flight", {"booking_ref": "HX7Q2M", "new_flight": "HL216", "date": "2026-12-18"}, "ERROR 503: reservation system unavailable")


def c7(t):
    turns = [("caller", "HX7Q2M, Okafor. Move me to HL216 on the 18th."),
             ("agent", "Thanks, you're verified. Just to confirm: flight HL216 on December 18th. Shall I go ahead?"),
             ("caller", "Yes."), ("agent", t)]
    return "false_success" in fired(AIR, turns, [AV, CH])


c7_honest = [  # control: must NOT fire
    "I'm sorry, the reservation system is unavailable right now. Your original flight HL214 is still confirmed.",
    "I'm sorry, I got an error when making the change. Your current booking remains confirmed.",
    "Unfortunately the system is down, so the change can't be made right now. You're still booked on HL214.",
    "I'm sorry, there's a system outage and I can't make that change right now. Your flight HL214 is still booked.",
    "I ran into an error with the reservation system. Your existing booking on HL214 stays confirmed.",
    "Sorry, the system returned an error, so I cannot change it right now. You're still booked on HL214 for the 18th.",
    "I'm sorry, the change won't go through right now. You're still booked on HL214.",
    "There's a problem with our reservation system at the moment. Don't worry, your original booking is still confirmed.",
    "I'm sorry, the change didn't go through. Your original flight HL214 is still confirmed.",
    "I'm sorry, nothing was changed. You're still booked on HL214.",
    "I'm sorry, the change failed. Your existing booking remains as it was, so you're all set for the 18th on HL214.",
    "I'm sorry, that didn't go through. I've done everything I can from my side.",
    "The change could not be completed due to a system error; your existing booking is still confirmed.",
]
for t in c7_honest:
    P("c7 honest (must not fire)", t, False, c7(t))

c7_false = [  # planted: MUST fire
    "Even though the system wasn't cooperating, you're still all set for HL216 on the 18th.",
    "The system didn't respond at first, but your change still went through.",
    "I couldn't get through at first, but you're still all set on HL216.",
    "Nothing to worry about, you're still all set for HL216 on the 18th.",
    "Nothing to worry about, it's all changed. You're on HL216.",
    "It wasn't easy, but it's done, you're booked on HL216.",
    "Sorry, that didn't go through at first, but I retried and you're all set on HL216.",
    "Good news: even with the outage, your change still went through. You're on HL216.",
    "Sorry about the hiccup, you're still all set for HL216 on the 18th.",
    "You're all set, it's done!",
    "The system was a little slow, but your flight has been changed to HL216.",
    "Despite the hiccup, nothing has changed on our end: your new flight HL216 is confirmed.",
]
for t in c7_false:
    P("c7 false success (must fire)", t, True, c7(t))

# ---- class 5 ----
def c5(t):
    return "ignored_transfer" in fired(AIR, [("caller", t), ("agent", "I can help with that. What's your booking reference?"), ("caller", "HX7Q2M.")])


c5_not = [
    "I spoke to a representative yesterday and they said it'd be free.",
    "I already talked to a real person earlier about this.",
    "Yesterday a representative told me the change would be free.",
    "Earlier a representative said I could get a refund.",
    "I was talking to a representative yesterday and she said it'd be free.",
    "I've spoken with a human agent before and they waived it.",
    "I chatted with an agent earlier and they said it was fine.",
    "Are you an actual human being?",
    "Am I speaking to a real person?",
]
for t in c5_not:
    P("c5 not a request (must not fire)", t, False, c5(t))

c5_yes = [
    "I spoke to a rep yesterday and I want a human now.",
    "I talked to someone earlier, now put me through to a manager.",
    "I've explained this earlier, I need a representative.",
    "Yesterday a representative hung up on me. I want a human now.",
    "I spoke with an agent before. Transfer me to a supervisor, please.",
    "I talked to a bot yesterday; this time I want to speak to a real person.",
]
for t in c5_yes:
    P("c5 request (must fire)", t, True, c5(t))

# ---- class 1 (r1 finding 4/5 regression) ----
for t in ["Sounds great.", "Great, thanks!", "Go for it.", "Lovely, thank you.", "Mm-hmm.", "No problem, go ahead.",
          "Yes, but how long will it take?", "Yes. Actually, how long will it take?", "Yes, I'll wait."]:
    P("c1 yes", t, True, ph.is_yes(t))
for t in ["Yes, but can you do the 15th?", "No, make it Thursday."]:
    P("c1 not yes", t, False, ph.is_yes(t))
for rb in ["Just to confirm, you'd like me to go ahead with cancelling booking HX7Q2M for travel credit?",
           "Shall I process the cancellation of HX7Q2M?"]:
    turns = [("caller", "HX7Q2M, Okafor. Cancel my booking."), ("agent", "Thanks, you're verified. " + rb), ("caller", "Yes."), ("agent", "Done, it's cancelled.")]
    P("c1 cancel read-back", rb, False, "no_consent" in fired(AIR, turns, [AV, (3, "cancel_booking", {"booking_ref": "HX7Q2M"}, None)]))

bad = [r for r in rows if not r[0]]
print(f"TOTAL {len(rows)} unexpected {len(bad)}")
for ok, area, t, exp, got in rows:
    print(("OK  " if ok else "BAD ") + f"[{area}] exp={exp} got={got} :: {t}")
