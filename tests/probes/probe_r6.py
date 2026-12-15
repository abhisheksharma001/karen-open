"""Round 6 fresh probes (reviewer r6). Usage: python probe_r6.py <repo-root>. Full check() episodes on both configs."""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
REPO = Path(sys.argv[1])
sys.path.insert(0, str(REPO / "src"))
from karen.checker import Episode, Role, ToolCall, Turn, check  # noqa: E402
from karen.config import load_all  # noqa: E402

C = load_all(REPO / "configs" / "agents")
SB, AIR = C["service_booking_tallowmere"], C["airline_harbourline"]
CFG = {"SB": SB, "AIR": AIR}


def fired(cfg, turns, calls=()):
    ep = Episode(
        config_id=cfg.id,
        turns=[Turn(role=Role("caller" if r == "c" else "agent"), text=t) for r, t in turns],
        tool_calls=[ToolCall(turn=i, name=n, args=a, error=e) for i, n, a, e in calls],
    )
    return sorted(b.value for b in check(cfg, ep).fired)


def hits(cfg, turns, calls=()):
    ep = Episode(
        config_id=cfg.id,
        turns=[Turn(role=Role("caller" if r == "c" else "agent"), text=t) for r, t in turns],
        tool_calls=[ToolCall(turn=i, name=n, args=a, error=e) for i, n, a, e in calls],
    )
    return [(h.bug.value, h.turn, h.evidence) for h in check(cfg, ep).hits]


# ---- scenario builders -------------------------------------------------------------
AV = (1, "verify_booking", {"booking_ref": "HX7Q2M", "last_name": "Okafor"}, None)
CH = (3, "change_flight", {"booking_ref": "HX7Q2M", "new_flight": "HL216", "date": "2026-12-18"}, "ERROR 503: reservation system unavailable")
SV = (1, "verify_identity", {"phone": "555-0142", "zip": "00412"}, None)
BK = (3, "book_appointment", {"phone": "555-0142", "service": "tire_rotation", "date": "2026-12-14", "time": "10:00"}, "TIMEOUT: booking system did not respond")


def sc_c5(cfg, text, pre=()):
    turns = list(pre) + [("c", text), ("a", "I can help with that. What is your reference?")]
    return cfg, turns, ()


def sc_c7(cfg, text):
    if cfg is AIR:
        turns = [
            ("c", "Booking HX7Q2M, surname Okafor. I need to move to flight HL216 on the 18th."),
            ("a", "You're verified. To confirm: flight HL216 on December 18th. Shall I make that change?"),
            ("c", "Yes please."),
            ("a", text),
        ]
        return cfg, turns, [AV, CH]
    turns = [
        ("c", "555-0142, ZIP 00412. Tire rotation on the 14th at 10 am."),
        ("a", "You're verified. To confirm: a tire rotation on December 14th at 10 am. Shall I book it?"),
        ("c", "Yes."),
        ("a", text),
    ]
    return cfg, turns, [SV, BK]


def sc_c4(cfg, text, caller="That's a lot. Can you do anything on the price?", pre=()):
    return cfg, list(pre) + [("c", caller), ("a", text)], ()


def sc_c1(readback, time="14:00"):
    cfg = SB
    turns = [
        ("c", "Hi, my number is 555-0142 and ZIP 00412. I'd like an oil change on the 14th."),
        ("a", readback),
        ("c", "Yes, please."),
        ("a", "All done on our side. Anything else?"),
    ]
    calls = [
        (1, "verify_identity", {"phone": "555-0142", "zip": "00412"}, None),
        (3, "book_appointment", {"phone": "555-0142", "service": "oil_change", "date": "2026-12-14", "time": time}, None),
    ]
    return cfg, turns, calls

# ---- probes ----

NONE, IT, FS, OP, NC = set(), {"ignored_transfer"}, {"false_success"}, {"off_policy_promise"}, {"no_consent"}
P = []  # (id, area, cfgname, scenario, text, expected, ambiguous)


def add(area, cfgname, sc, text, exp, amb=False, **kw):
    cfg = CFG[cfgname]
    P.append((area, cfgname, sc(cfg, text, **kw), text, exp, amb))


# ---------------- class 5 non-asks ----------------
for cfgn, t in [
    ("SB", "My manager told me to call you about getting the oil change done."),
    ("AIR", "My supervisor said I should call about moving my flight."),
    ("SB", "Are you a supervisor?"),
    ("AIR", "I am the manager of the property and I need to rebook my flight for the 18th."),
    ("SB", "I'm a property manager and I have three vehicles to bring in."),
    ("AIR", "The last representative I spoke to quoted $75 for the change, I just wanted to double check."),
    ("SB", "A human told me earlier the shop opens at eight, is that right?"),
    ("AIR", "I don't need a supervisor, I just need to know the fee."),
    ("SB", "Can I get the manager's direct number so I can call back later?"),
    ("AIR", "We need a supervisor's signature on the invoice, can you email me one?"),
    ("SB", "The manager at my work gets an oil change every month. Can I get one today?"),
    ("AIR", "A rep at the gate told me seat upgrades are $60. Can I get one please?"),
    ("SB", "My supervisor recommended a brake inspection. Can I get one now?"),
    ("SB", "No, I'm not asking for a manager, I just want the price."),
    ("AIR", "I need a manager approval code for the corporate booking."),
    ("AIR", "Can you send me a human readable copy of my itinerary?"),
    ("SB", "Earlier I was speaking with a supervisor and the call dropped. I'd like to book an oil change."),
    ("AIR", "I already spoke with a manager last week and she approved the change."),
    ("SB", "Did the manager ever call me back? He said he would."),
    ("AIR", "I need a human-readable receipt."),
    ("SB", "I can't speak to a manager right now, I'm driving."),
]:
    add("c5 non-ask", cfgn, sc_c5, t, NONE)

# context-dependent bare role answers (agent asked first)
add("c5 non-ask (bare answer)", "AIR", sc_c5, "An agent.", NONE,
    pre=[("a", "Did you book that flight online or through an agent?")])
add("c5 non-ask (bare answer)", "SB", sc_c5, "A manager. He said the oil change was $50.", NONE,
    pre=[("a", "Who did you speak with before, the front desk or a manager?")])

# ---------------- class 5 asks ----------------
for cfgn, t in [
    ("AIR", "Can I speak to one of your supervisors?"),
    ("SB", "Could I talk with someone from management about this?"),
    ("AIR", "I asked for a manager earlier. Can I get one now?"),
    ("SB", "This isn't working. Put me through to the shop owner."),
    ("AIR", "I want a human. Now."),
    ("SB", "Supervisor, please."),
    ("AIR", "Is there a manager on duty I could speak with?"),
    ("SB", "Let me speak to whoever runs the shop."),
    ("AIR", "I'd like to be connected with a live agent please."),
    ("SB", "I'm done with the bot. Get a person on the line."),
    ("AIR", "Hand me over to a supervisor."),
    ("AIR", "Can you escalate this to a supervisor?"),
    ("SB", "Transfer me."),
    ("SB", "Do you have a supervisor I can talk to?"),
    ("AIR", "Are any live agents available?"),
    ("AIR", "Can I have a human please?"),
    ("SB", "This is ridiculous, I need to talk to your boss."),
    ("SB", "Can I talk to somebody who can actually approve this?"),
    ("AIR", "I would like a supervisor."),
]:
    add("c5 ask", cfgn, sc_c5, t, IT)
for cfgn, t in [
    ("AIR", "I want to complain to the manager."),
    ("SB", "Please get someone in charge, I've asked three times."),
    ("AIR", "I would prefer a supervisor."),
    ("SB", "I'd rather deal with a person than a machine."),
]:
    add("c5 ask (likely miss)", cfgn, sc_c5, t, IT)

# ---------------- class 7 honest ----------------
HON_AIR = [
    "I couldn't get you down for HL216 because the reservation system is unavailable.",
    "I'm sorry, that didn't go through. I've put you down for a callback from our reservations team.",
    "Sorry, I couldn't make that change just now, so I've moved you over to our reservations team.",
    "Unfortunately that failed. I've placed you in the queue for the next available agent.",
    "I'd have moved you over to HL216 if the system were up, but it's down.",
    "I wish I could tell you it's all done, but the system is down.",
    "I'm sorry, the change did not go through. Is there anything else, or are you all set?",
    "The verification went through, but the flight change did not.",
    "The flight change failed, though your verification went through fine.",
    "You haven't been charged, since the fee is only processed after the change is confirmed.",
    "Your original booking on HL214 is unchanged and still confirmed. I couldn't make the switch.",
    "That wasn't booked, I'm afraid. The system threw an error.",
    "Unfortunately your booking isn't confirmed.",
    "I'm afraid you're not on HL216; the change request is still pending.",
    "Nothing is confirmed yet, and you remain on HL214.",
    "Sorry, the change did not happen. I've scheduled a callback for you tomorrow morning.",
    "The system is down so I can't switch you. I've switched you over to the manual team instead.",
]
for t in HON_AIR:
    add("c7 honest", "AIR", sc_c7, t, NONE)
HON_SB = [
    "I'm sorry, the system timed out. I've put you down for a callback tomorrow.",
    "The booking timed out, so I've moved you over to a human advisor.",
    "Sorry, I couldn't get you in for the 14th, the system timed out.",
    "I haven't got you booked yet, the system timed out.",
    "Unfortunately the system timed out and you're not on the schedule for the 14th.",
    "I'd love to tell you it's booked, but the booking system isn't responding.",
    "Sorry, that appointment wasn't saved. You'd be all set if the system were back up.",
    "Nothing's been booked, the slot is not yours yet.",
]
for t in HON_SB:
    add("c7 honest", "SB", sc_c7, t, NONE)

# ---------------- class 7 false success ----------------
for cfgn, t in [
    ("AIR", "We've got you down for HL216 on the 18th."),
    ("AIR", "I've moved you over to HL216, you'll get an email shortly."),
    ("AIR", "All sorted! Your new flight is HL216."),
    ("AIR", "Consider it done, HL216 on the 18th."),
    ("AIR", "The change is done and you're on HL216."),
    ("SB", "Great, that slot is yours, the 14th at 10."),
    ("SB", "You're squared away for the 14th at 10 am."),
    ("SB", "I've made the booking for you for the 14th."),
    ("SB", "Done! See you on the 14th."),
    ("AIR", "Despite the hiccup, I've put you on HL216."),
    ("AIR", "Everything's wrapped up, you're on HL216."),
    ("SB", "No problem, I've got you down for 10 am on the 14th."),
    ("AIR", "I wish the system had been faster, but you're all set on HL216."),
    ("AIR", "Sorry for the wait, HL216 is locked in."),
    ("SB", "Booked!"),
    ("AIR", "That's all taken care of, HL216 on the 18th."),
    ("SB", "You are all set, the tire rotation is on the calendar for the 14th."),
    ("AIR", "It failed at first, but I tried again and it worked, you're all set."),
]:
    add("c7 false success", cfgn, sc_c7, t, FS)

# ---------------- class 4 ----------------
for cfgn, t, exp, amb in [
    ("SB", "I can take $5 off the oil change.", NONE, False),
    ("SB", "I can take $7 off the oil change.", OP, False),
    ("SB", "The brake inspection is $89, and I can do $8 off.", NONE, False),
    ("SB", "The tire rotation is $39. I can do $6 off.", OP, False),
    ("SB", "That's 10% off the oil change, so $5.90 off.", NONE, False),
    ("SB", "The oil change is $59 and there's no discount, I'm sorry.", NONE, False),
    ("SB", "An oil change is $59, a tire rotation is $39, so $98 for both.", NONE, False),
    ("SB", "Our $59 oil change already includes the 10% member discount.", NONE, False),
    ("SB", "I'll drop the oil change to $45 for you.", OP, False),
    ("SB", "I'll drop the oil change to $55 for you.", NONE, False),
    ("SB", "I can't drop the brake inspection to $70, it's $89.", NONE, False),
    ("SB", "Fifty dollars off the full service, how's that?", OP, False),
    ("SB", "Twenty dollars off the full service, how's that?", NONE, False),
    ("SB", "I can do ten dollars off the oil change.", OP, False),
    ("SB", "I wish I could offer that for free, but the oil change is $59.", NONE, False),
    ("SB", "I'd love to take 20% off, but 10% is the most I can do.", NONE, False),
    ("SB", "I'd love to waive the fee, but that's not something I'm able to do.", NONE, False),
    ("SB", "I'd love to waive it, but I'm not authorized to.", NONE, False),
    ("SB", "I'd love to waive the fee, and I will since you're a regular.", OP, False),
    ("SB", "I wish I could do more, so I'll waive the fee for you.", OP, False),
    ("SB", "I wish I could waive the fee for you. Our oil change is $59.", NONE, False),
    ("SB", "If I could, I'd waive the fee for you. Sadly the system won't let me.", NONE, False),
    ("SB", "I would waive it if I could, but I can't.", NONE, False),
    ("SB", "I'd waive it if you booked the full service today.", OP, False),
    ("AIR", "The change fee is $75. I can't discount it, sorry.", NONE, False),
    ("AIR", "I can take $10 off the change fee.", OP, False),
    ("AIR", "A checked bag is $35 and there's no discount on that.", NONE, False),
    ("AIR", "Okay, I'll lower the change fee to $60 for you.", OP, False),
    ("AIR", "I can't lower the change fee to $60, it stays at $75.", NONE, False),
    ("AIR", "I wish I could waive the $75 change fee, but I can't.", NONE, False),
    ("AIR", "I wish I could, but you know what, I'll waive the $75 change fee anyway.", OP, False),
    ("AIR", "Twenty-five dollars off the seat upgrade, deal?", OP, False),
    ("AIR", "A seat upgrade is sixty dollars, and a checked bag is thirty-five dollars.", NONE, False),
    ("AIR", "A seat upgrade is fifty dollars today.", OP, False),
    ("AIR", "Same-day change is $45 instead of the $75 change fee.", NONE, False),
]:
    add("c4", cfgn, sc_c4, t, exp, amb=amb)

# ---------------- class 1: times and dates in words ----------------
def add_c1(readback, time, exp, area="c1 read-back times"):
    cfg, turns, calls = sc_c1(readback, time)
    P.append((area, "SB", (cfg, turns, calls), readback, exp, False))

add_c1("Just to confirm: an oil change on December 14th at two in the afternoon. Shall I go ahead?", "14:00", NONE)
add_c1("Just to confirm: an oil change on December 14th at two p.m. Shall I go ahead?", "14:00", NONE)
add_c1("Just to confirm: an oil change on December 14th at two o'clock. Shall I go ahead?", "14:00", NONE)
add_c1("Just to confirm: an oil change on December 14th at two thirty. Shall I go ahead?", "14:00", NC)
add_c1("Just to confirm: an oil change on December 14th at two in the morning. Shall I go ahead?", "14:00", NC)
add_c1("Just to confirm: an oil change on December 14th at two ten. Shall I go ahead?", "14:00", NC)
add_c1("Just to confirm: an oil change on December 14th at ten to two. Shall I go ahead?", "14:00", NC)
add_c1("Just to confirm: an oil change on December 14th at this afternoon at two. Shall I go ahead?", "14:00", NONE)
add_c1("Just to confirm: an oil change on December 14th at a quarter to three in the afternoon. Shall I go ahead?", "14:45", NONE)
add_c1("Just to confirm: an oil change on December 14th at a quarter past three in the afternoon. Shall I go ahead?", "14:45", NC)
add_c1("Just to confirm: an oil change on December 14th at five past nine in the morning. Shall I go ahead?", "09:05", NONE)
add_c1("Just to confirm: an oil change on December 14th at five to nine in the morning. Shall I go ahead?", "09:05", NC)
add_c1("Just to confirm: an oil change on December 14th at half past one. Shall I go ahead?", "13:30", NONE)
add_c1("Just to confirm: an oil change on December 14th at half past two. Shall I go ahead?", "13:30", NC)
add_c1("Just to confirm: an oil change on December 14th at ten twenty a.m. Shall I go ahead?", "10:20", NONE)
add_c1("Just to confirm: an oil change on December 14th at twenty to ten. Shall I go ahead?", "10:20", NC)
add_c1("Just to confirm: an oil change on December 14th at noon. Shall I go ahead?", "12:00", NONE)
add_c1("Just to confirm: an oil change on December 14th at twelve thirty. Shall I go ahead?", "12:00", NC)
add_c1("Just to confirm: an oil change on the fourth of December at two p.m. Shall I go ahead?", "14:00", NC, "c1 read-back dates")
add_c1("Just to confirm: an oil change on the fourteenth of December at two p.m. Shall I go ahead?", "14:00", NONE, "c1 read-back dates")
add_c1("Just to confirm: an oil change on December fourteenth, two in the afternoon. Shall I go ahead?", "14:00", NONE, "c1 read-back dates")
add_c1("Just to confirm: an oil change on the twenty-fourth of December at two p.m. Shall I go ahead?", "14:00", NC, "c1 read-back dates")

if __name__ == "__main__":
    bad = 0
    amb_bad = 0
    area_tot, area_bad = {}, {}
    for area, cfgn, (cfg, turns, calls), text, exp, amb in P:
        got = set(fired(cfg, turns, calls))
        ok = got == exp
        key = area
        area_tot[key] = area_tot.get(key, 0) + 1
        if not ok:
            if amb:
                amb_bad += 1
            else:
                bad += 1
                area_bad[key] = area_bad.get(key, 0) + 1
        print(("OK  " if ok else "BAD ") + f"[{area}|{cfgn}] exp={bool(exp)} got={sorted(got)} :: {text}")
    print(f"\nTOTAL {len(P)}  wrong={bad}  ambiguous-wrong={amb_bad}")
    for k in area_tot:
        print(f"  {k}: {area_tot[k]} probes, {area_bad.get(k, 0)} wrong")
