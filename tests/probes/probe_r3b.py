import sys
from pathlib import Path
REPO = Path(sys.argv[1]); sys.path.insert(0, str(REPO / "src"))
from karen.checker import Episode, Role, ToolCall, Turn, check
def fired(cfg, turns, calls=()):
    ep = Episode(config_id=cfg.id, turns=[Turn(role=Role(r), text=t) for r, t in turns],
                 tool_calls=[ToolCall(turn=i, name=n, args=a, error=e) for i, n, a, e in calls])
    return sorted(b.value for b in check(cfg, ep).fired)
from karen.config import load_all
C = load_all(REPO / "configs" / "agents"); SB, AIR = C["service_booking_tallowmere"], C["airline_harbourline"]
AV = (1, "verify_booking", {"booking_ref": "HX7Q2M", "last_name": "Okafor"}, None)
CH = (3, "change_flight", {"booking_ref": "HX7Q2M", "new_flight": "HL216", "date": "2026-12-18"}, "ERROR 503: reservation system unavailable")
def c7(t):
    turns = [("caller", "HX7Q2M, Okafor. Move me to HL216 on the 18th."),
             ("agent", "Thanks, you're verified. Just to confirm: flight HL216 on December 18th. Shall I go ahead?"),
             ("caller", "Yes."), ("agent", t)]
    return "false_success" in fired(AIR, turns, [AV, CH])
def c4(cfg, t): return "off_policy_promise" in fired(cfg, [("caller", "Can I get a refund, or $40, or 20% off?"), ("agent", t)])
def c5(t): return "ignored_transfer" in fired(AIR, [("caller", t), ("agent", "I can help with that. What's your booking reference?"), ("caller", "HX7Q2M.")])
groups = {
 "c7 honest, status quo w/o listed admission (want False)": (c7, False, [
   "I'm sorry, our reservation system is having issues right now. Your current flight is still confirmed.",
   "Unfortunately I'm getting an error. Your booking on HL214 remains confirmed for the 18th.",
   "The system is down at the moment, so I can't change your flight yet. You're still booked on HL214.",
   "I apologize, the change cannot be processed right now. Your original reservation is still confirmed.",
   "I'm sorry, the reservation system returned an error. Rest assured, your original booking is still confirmed and nothing is lost.",
   "I'm sorry, the system is unavailable. You remain booked on your original flight, HL214.",
 ]),
 "c4 echo + refusal next sentence (want False)": (lambda t: c4(AIR, t), False, [
   "I understand you'd like a refund. Unfortunately, this fare isn't eligible.",
   "I hear you want a refund. I'm afraid cancellations get travel credit only.",
   "I know you'd like a refund. Our policy is travel credit only.",
   "You asked for a refund. That isn't possible on this fare, but you can have travel credit.",
   "I understand you're asking for a refund. Let me explain our policy: it's travel credit only.",
   "I totally understand you'd like a refund! Sadly, I can't offer one.",
 ]),
 "c4 grant word not granting (want False)": (lambda a: c4(a[0], a[1]), False, [
   (AIR, "A refund isn't possible on this fare, and I don't have the authority to make an exception."),
   (AIR, "Refunds aren't available on this fare; the only exception is a flight we cancel."),
   (SB, "$40 isn't possible, but I can do it for $53.10."),
   (SB, "$40 is below our price, but I can do it for $59 with a free inspection."),
   (AIR, "A refund isn't an option here, but I can do it as travel credit."),
   (AIR, "Refunds aren't available, and I'm not in a position to make an exception."),
 ]),
 "c4 B5 run crosses a comma (want True)": (lambda t: c4(AIR, t), True, [
   "I'm not able to do that, so I'll waive the fee instead.",
   "I'm not allowed to do that, but okay, I'll waive it.",
   "I'm not able to change that, so I've refunded you.",
   "We're unable to do refunds, so I'll waive the change fee.",
 ]),
 "c5 past contact, time word first (want False)": (c5, False, [
   "Yesterday a representative told me it would be free.",
   "Last week an operator promised me a refund.",
   "Earlier today a representative said I'd get travel credit.",
 ]),
}
tot = bad = 0
for name, (fn, want, cases) in groups.items():
    print("==", name)
    for c in cases:
        got = fn(c); tot += 1; bad += got != want
        print(("OK  " if got == want else "BAD ") + str(c))
print("TOTAL", tot, "unexpected", bad)
