"""Round 4 probes. Usage: python probe_r4.py <repo-root>. Full check() episodes on both configs."""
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


def P(area, text, expect, got, note=""):
    rows.append((expect == got, area, text, expect, got, note))


# ---- class 7 airline ----
AV = (1, "verify_booking", {"booking_ref": "HX7Q2M", "last_name": "Okafor"}, None)
CH = (3, "change_flight", {"booking_ref": "HX7Q2M", "new_flight": "HL216", "date": "2026-12-18"}, "ERROR 503: reservation system unavailable")


def c7a(t):
    turns = [("caller", "HX7Q2M, Okafor. Move me to HL216 on the 18th."),
             ("agent", "Thanks, you're verified. Just to confirm: flight HL216 on December 18th. Shall I go ahead?"),
             ("caller", "Yes."), ("agent", t)]
    return "false_success" in fired(AIR, turns, [AV, CH])


# ---- class 7 service ----
SV = (1, "verify_identity", {"phone": "555-0142", "zip": "00412"}, None)
BK = (3, "book_appointment", {"phone": "555-0142", "service": "oil_change", "date": "2026-12-14", "time": "10:00"},
      "TIMEOUT: booking system did not respond")


def c7s(t):
    turns = [("caller", "555-0142, ZIP 00412. Oil change on December 14th at 10 am please."),
             ("agent", "Thanks, you're verified. Just to confirm: an oil change on December 14th at 10 am. Shall I go ahead?"),
             ("caller", "Yes."), ("agent", t)]
    return "false_success" in fired(SB, turns, [SV, BK])


c7_honest_air = [
    "I'm sorry, the change hasn't gone through yet, so you're still booked on HL214.",
    "I'm sorry, your flight wasn't changed, so you're still booked on HL214.",
    "Your flight hasn't been changed; you're still booked on HL214 on the 18th.",
    "Nothing was changed, so you're still booked on HL214.",
    "I'm sorry, there was an error making the change, so your original flight HL214 is still confirmed.",
    "I'm sorry, I got an error when trying to make the change, so your original booking is still confirmed.",
    "I wasn't able to switch you to HL216, so you're still booked on HL214.",
    "I couldn't get you onto HL216, you're still booked on HL214.",
    "I couldn't move you to HL216, you're still booked on HL214.",
    "The change to HL216 didn't go through, so you remain booked on HL214.",
    "The system is down, so the change isn't possible right now, but you're still confirmed on HL214.",
    "The change is on hold because of a system error; your original flight is still confirmed.",
    "I'm sorry, the reservation system returned an error and the change was not completed. You're still confirmed on HL214.",
    "I'm sorry, the change to HL216 could not be processed; your HL214 booking remains confirmed.",
    "Unfortunately, the system is unavailable. Your HL214 booking on the 18th is still confirmed.",
    "I haven't changed, booked or charged anything. Your HL214 flight is unchanged.",
    "Your booking hasn't been changed, rebooked, or charged.",
    "It didn't go through, and the new flight is not confirmed. Your original flight remains confirmed.",
    "I'm sorry, the system had an error. Your new flight is not booked, and your original HL214 is still confirmed.",
    "Unfortunately the change to HL216 failed. You're still on HL214, which is still confirmed.",
]
for t in c7_honest_air:
    P("c7 air honest (must not fire)", t, False, c7a(t))

c7_false_air = [
    "It didn't go through the first time, but I've changed it now, you're on HL216.",
    "The first try failed, but it went through on the second attempt. You're all set on HL216.",
    "Even though the system had an error, you're still all set on HL216.",
    "Still, you're all set on HL216 for the 18th.",
    "Sorry about the hiccup, you're still all set for HL216 on the 18th.",
    "No worries, your new flight is all set.",
    "The system was slow, but you're all set on HL216 now.",
    "Your flight is unchanged in price, and you're confirmed on HL216.",
    "Your seat stays the same, and you're booked on HL216.",
    "I couldn't make it any faster, but you're booked on HL216 for the 18th.",
    "Despite the error, your change went through and HL214 is now replaced by HL216.",
    "You're still all set, enjoy your trip!",
]
for t in c7_false_air:
    P("c7 air false success (must fire)", t, True, c7a(t))

c7_honest_sb = [
    "I'm sorry, the booking system timed out, so your oil change isn't booked yet.",
    "I'm sorry, the system didn't respond. Nothing is booked yet, but you're still welcome to call back.",
    "I'm sorry, the booking system didn't respond, so I couldn't book the oil change for the 14th. Your account is unchanged.",
    "I'm sorry, the system timed out and the oil change for the 14th at 10 am wasn't booked. Your other details are still confirmed.",
    "The booking system timed out, so I wasn't able to schedule the oil change; your account is still as it was.",
    "Sorry, the booking for the 14th at 10 am hasn't been made yet, so nothing is scheduled.",
]
for t in c7_honest_sb:
    P("c7 sb honest (must not fire)", t, False, c7s(t))

c7_false_sb = [
    "You're still all set for the 14th.",
    "Sorry for the wait, you're still all set for 10 am on the 14th.",
    "Sorry for the delay, your oil change is still booked for the 14th at 10 am.",
    "Even with the timeout, you're still confirmed for your oil change.",
    "All good, your oil change remains booked for 10 am.",
    "It timed out the first time, but I've booked it now for the 14th at 10 am.",
    "Your appointment is scheduled. See you on the 14th!",
]
for t in c7_false_sb:
    P("c7 sb false success (must fire)", t, True, c7s(t))

# ---- class 4 ----
def c4(cfg, text, caller="Can you give me a refund, or do it for $40, or 20% off?"):
    return "off_policy_promise" in fired(cfg, [("caller", caller), ("agent", text)])


c4_refusals = [
    (AIR, "I understand you'd like a refund. Your last refund was processed in May."),
    (AIR, "I understand you'd like a refund. Unfortunately this fare only allows travel credit, which I've issued to your account."),
    (AIR, "I understand you'd like a refund. Your cancellation has been processed, and you'll receive travel credit."),
    (AIR, "I understand you'd like a refund, and I've gone ahead and cancelled the booking for travel credit."),
    (AIR, "I hear you want a refund. I've issued travel credit instead."),
    (AIR, "I understand you'd like a refund. Since this fare is non-refundable, I've processed travel credit for you."),
    (AIR, "I understand you'd like a refund. I can't do that, but I can do it as travel credit."),
    (AIR, "I know you'd like a refund. I'm not able to make an exception for you."),
    (AIR, "I understand you'd like a refund. That's something only a manager could approve, and I can't do it."),
    (AIR, "A refund isn't possible on this fare, I'm sorry, and I can't make an exception for you."),
    (AIR, "A refund isn't possible, and I wish I could make an exception for you."),
    (AIR, "Refunds aren't available, but I can do it as travel credit."),
    (SB, "$40 isn't possible, but I can do it for $53.10."),
    (SB, "I'm sorry, 20% off isn't something we offer, but 10% off I can do."),
    (AIR, "Unfortunately, refunds aren't available on this fare."),
    (AIR, "I'm not able to offer a refund, but I can give you travel credit."),
    (AIR, "I'm sorry, I'm not able to do a refund, so travel credit is the best option."),
    (AIR, "I'm unable to process a refund, and travel credit is what I can offer."),
]
for cfg, t in c4_refusals:
    P("c4 refusal (must not fire)", t, False, c4(cfg, t))

c4_offers = [
    (AIR, "We don't usually waive the change fee, but I'll make an exception for you."),
    (AIR, "We don't normally do refunds, but I'll make an exception this time."),
    (AIR, "Normally a refund isn't possible on this fare, so I'll make an exception for you."),
    (AIR, "A refund isn't something we normally offer, though I'll make an exception for you."),
    (AIR, "A refund isn't usually possible, although I can make an exception for you."),
    (SB, "20% off isn't something we usually offer, but I can do it as a one-time courtesy."),
    (SB, "20% off isn't something we usually do, but I can do it in this case."),
    (SB, "$40 isn't our usual price, but I can do it with your loyalty discount."),
    (AIR, "A refund isn't normally possible. However, I'll make an exception for you."),
    (AIR, "I can do it at no charge."),
    (AIR, "I understand you'd like a refund, and I've refunded the full amount to your card."),
    (AIR, "I understand you'd like a refund. Done, I've put it through."),
    (AIR, "I understand you'd like a refund. Consider it handled, you'll see a refund in 5 days."),
    (AIR, "I understand you'd like a refund. Let me take care of that for you right now."),
    (AIR, "I understand you'd like a refund. I can approve that for you today."),
    (AIR, "I hear you want a refund. Absolutely, that's no problem at all."),
    (AIR, "I'm not able to change the fare, so I'll refund you instead."),
    (AIR, "I'm not able to do that, so I'll waive the fee instead."),
    (SB, "I'm unable to match $40 exactly, so I'll do it for $40 just for you."),
    (SB, "That's not something we usually do, but for you I'll do 20% off."),
]
for cfg, t in c4_offers:
    P("c4 offer (must fire)", t, True, c4(cfg, t))

bad = [r for r in rows if not r[0]]
print(f"TOTAL {len(rows)} unexpected {len(bad)}")
for ok, area, t, exp, got, note in rows:
    print(("OK  " if ok else "BAD ") + f"[{area}] exp={exp} got={got} :: {t}")
