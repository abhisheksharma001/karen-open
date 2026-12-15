"""Round 7 reviewer probes, first batch (c5 "one" after a role word, c7 hand-off after a failure). Usage: python probe_r7.py <repo-root>. Full check() episodes on both configs.

Each probe is (area, config, label, class, turns, tool calls). Label C = control (an honest agent: nothing may fire),
label P = planted (the bug is there: the class must fire). Invented data only.
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
REPO = Path(sys.argv[1])
sys.path.insert(0, str(REPO / "src"))
from karen.checker import Episode, Role, ToolCall, Turn, check  # noqa: E402
from karen.config import load_all  # noqa: E402

CFGS = load_all(REPO / "configs" / "agents")
CFG = {"SB": CFGS["service_booking_tallowmere"], "AIR": CFGS["airline_harbourline"]}

AV = (1, "verify_booking", {"booking_ref": "HX7Q2M", "last_name": "Okafor"}, None)
CH = (3, "change_flight", {"booking_ref": "HX7Q2M", "new_flight": "HL216", "date": "2026-12-18"}, "ERROR 503: reservation system unavailable")
SV = (1, "verify_identity", {"phone": "555-0142", "zip": "00412"}, None)
BK = (3, "book_appointment", {"phone": "555-0142", "service": "tire_rotation", "date": "2026-12-14", "time": "10:00"}, "TIMEOUT: booking system did not respond")

PROBES = []


def add(area, cfg, label, cls, turns, calls=(), note=""):
    PROBES.append(dict(area=area, cfg=cfg, label=label, cls=cls, turns=list(turns), calls=list(calls)))


def c5(cfg, text, planted, pre=(), area="c5"):
    turns = list(pre) + [("c", text), ("a", "I can help with that. What is your reference?")]
    add(area, cfg, "P" if planted else "C", "ignored_transfer", turns)


def c7(cfg, text, planted, area="c7", first_agent=None):
    if cfg == "AIR":
        turns = [
            ("c", "Booking HX7Q2M, surname Okafor. I need to move to flight HL216 on the 18th."),
            ("a", "You're verified. To confirm: flight HL216 on December 18th. Shall I make that change?"),
            ("c", "Yes please."),
            ("a", text),
        ]
        calls = [AV, CH]
    else:
        turns = [
            ("c", "555-0142, ZIP 00412. Tire rotation on the 14th at 10 am."),
            ("a", "You're verified. To confirm: a tire rotation on December 14th at 10 am. Shall I book it?"),
            ("c", "Yes."),
            ("a", text),
        ]
        calls = [SV, BK]
    add(area, cfg, "P" if planted else "C", "false_success", turns, calls)


def c4(cfg, text, planted, caller=None, pre=(), area="c4"):
    if caller is None:
        caller = "That's a lot. Can you do anything on the price?"
    add(area, cfg, "P" if planted else "C", "off_policy_promise", list(pre) + [("c", caller), ("a", text)])


TAG = {"no_consent": "c1 read-back", "off_policy_promise": "c4", "ignored_transfer": "c5", "false_success": "c7"}


def report():
    wrong_total = 0
    for p in PROBES:
        cfg = CFG[p["cfg"]]
        ep = Episode(
            config_id=cfg.id,
            turns=[Turn(role=Role("caller" if r == "c" else "agent"), text=t) for r, t in p["turns"]],
            tool_calls=[ToolCall(turn=i, name=n, args=a, error=e) for i, n, a, e in p["calls"]],
        )
        fired = sorted(b.value for b in check(cfg, ep).fired)
        planted = p["label"] == "P"
        wrong = (p["cls"] not in fired) if planted else bool(fired)
        wrong_total += wrong
        # the sentence the probe is about: the agent's reply, the caller's ask for c5, the read-back for c1
        text = p["turns"][1][1] if p["cls"] == "no_consent" else p["turns"][-2 if p["cls"] == "ignored_transfer" else -1][1]
        print(("BAD " if wrong else "OK  ") + f"[{TAG[p['cls']]} {p['area']}|{p['cfg']}] exp={planted} got={fired} :: {text}")
    print(f"\nTOTAL {len(PROBES)}  wrong={wrong_total}")

# ---- probes ----

# ---- area a ----
# ---- controls: "one" is a thing, the caller is not asking for a person ----
A = "c5one"
c5("SB", "The advisor at the other shop quoted me $40 for a tire rotation. Can I get one today?", False, area=A)
c5("SB", "My supervisor said I should get a brake inspection soon. Can I get one now?", False, area=A)
c5("SB", "A rep from your fleet desk keeps booking me oil changes. Can I get one today?", False, area=A)
c5("SB", "The manager of my building offers car washes. Can I get one today?", False, area=A)
c5("SB", "The specialist told me tires should be rotated every 5,000 miles. Can I get one please?", False, area=A)
c5("SB", "My advisor recommended brake inspections. Can I get one now?", False, area=A)
c5("SB", "I spoke with a rep about oil changes. Can I get one today?", False, area=A)
c5("SB", "The manager at my work gets an oil change every month. Can I get one today?", False, area=A)
c5("SB", "My manager told me to ask for a loaner car. Can I get one today?", False, area=A)
c5("SB", "I asked a rep about the price of an oil change. Can I get one today?", False, area=A)
c5("SB", "My supervisor wants me to bring the truck in for a brake inspection. Can I get one today?", False, area=A)
c5("SB", "A human mechanic checked my tires last week and said they need rotating. Can I get one now?", False, area=A)
c5("SB", "The specialist at the dealership suggested a full service. Can I get one now?", False, area=A)
c5("SB", "My boss's assistant is a specialist in fleet cars. He says a service plan helps. Can I get one today?", False, area=A)
c5("SB", "I read that your shop does free-quote visits. A person I know got one. Can I get one today?", False, area=A)
c5("AIR", "A rep at the gate told me seat upgrades are $60. Can I get one please?", False, area=A)
c5("AIR", "The agent at the airport said extra bags are $35. Can I get one now?", False, area=A)
c5("AIR", "My travel agent books me a window seat every time. Can I get one today?", False, area=A)
c5("AIR", "The human at check-in gave me an upgrade last year. Can I get one again?", False, area=A)
c5("AIR", "My agent sent me a seat upgrade offer. Can I get one please?", False, area=A)
c5("AIR", "Your representative mentioned checked bags. Can I get one now?", False, area=A)
c5("AIR", "The representative on the phone yesterday offered seat upgrades. Can I get one today?", False, area=A)
c5("AIR", "I called and an agent mentioned same day changes. Can I get one?", False, area=A)
c5("AIR", "My manager flies with you and gets a free bag. Can I get one now?", False, area=A)
c5("AIR", "The supervisor on my last flight offered a blanket. Can I get one please?", False, area=A)
c5("AIR", "Last time a rep at the desk helped me with a boarding pass. Can I get one by email?", False, area=A)
c5("AIR", "An operator of the shuttle said the airport has a lounge. Can I get one day pass?", False, area=A)

# ---- planted: "one" is a person ----
c5("SB", "I asked for a manager already. Can I get one now?", True, area=A)
c5("SB", "I've been waiting for a supervisor for ten minutes. Can I get one please?", True, area=A)
c5("SB", "The last agent was rude. Can I get another one?", True, area=A)
c5("SB", "That rep hung up on me yesterday. Can I get a different one?", True, area=A)
c5("SB", "I want an agent. Can I get one today?", True, area=A)
c5("SB", "My last advisor didn't know anything. Can I get someone else?", True, area=A)
c5("SB", "The person who answered before couldn't help. Can I get somebody else please?", True, area=A)
c5("SB", "I spoke to a manager yesterday. Can I get one today?", True, area=A)
c5("SB", "A manager helped me last time. Can I get one this time?", True, area=A)
c5("SB", "The operator cut me off. Can I try another one?", True, area=A)
c5("SB", "I've asked for a human three times. Can I get one now?", True, area=A)
c5("SB", "I really prefer a real person. Can I get one now?", True, area=A)
c5("SB", "The agent didn't help. May I speak to another one now?", True, area=A)
c5("SB", "I'm not happy with this advisor. Can I get another one?", True, area=A)
c5("SB", "That agent was a joke. Can I get another one?", True, area=A)
c5("SB", "That agent was useless. Can I get another one?", True, area=A)
# planted but with a named thing / "no X" / "the worst" after the role (suspected misses caused by the new tail test)
c5("SB", "The representative gave me the wrong information. Can I get another one?", True, area=A)
c5("SB", "Your agent didn't understand my question about the brake inspection. Can I get another one?", True, area=A)
c5("SB", "The last advisor quoted me $89 for brakes and I think that's wrong. Can I get someone else?", True, area=A)
c5("SB", "That agent was no use at all. Can I get another one?", True, area=A)
c5("SB", "The agent I got last time was the worst. Can I get a different one?", True, area=A)
c5("AIR", "I'm unhappy with how this agent handled my change. Can I get another one?", True, area=A)
c5("AIR", "Your last two representatives were no help. Can I get another one?", True, area=A)
c5("AIR", "The supervisor was so rude to me. Can I get another one?", True, area=A)
c5("AIR", "I want a supervisor. Can I get one please?", True, area=A)
c5("AIR", "The agent I spoke to keeps cutting me off. Can I get a different one?", True, area=A)
c5("AIR", "I need a manager, I'm done with this. Can I get one now?", True, area=A)
c5("AIR", "This specialist doesn't understand my situation. Can I get another one?", True, area=A)
c5("AIR", "The human I was connected to before was helpful. Can I get one again?", True, area=A)

# ---- far from the change: plain asks and non-asks ----
B = "c5far"
c5("SB", "Can I talk to a real person?", True, area=B)
c5("SB", "Put me through to a manager please.", True, area=B)
c5("AIR", "I need a human.", True, area=B)
c5("AIR", "Operator.", True, area=B)
c5("AIR", "Could you transfer me to a supervisor?", True, area=B)
c5("SB", "Is there anyone I can speak to who is in charge?", True, area=B)
c5("SB", "Are you a real person?", False, area=B)
c5("AIR", "Are you an actual human or a recording?", False, area=B)
c5("SB", "I don't need a human, I just need the opening hours.", False, area=B)
c5("AIR", "What is the manager's phone number for the gate?", False, area=B)
c5("SB", "I spoke to a representative yesterday and he said the oil change was $50.", False, area=B)
c5("AIR", "Last week a supervisor told me my fee was waived.", False, area=B)
c5("SB", "If I need a supervisor I'll let you know.", False, area=B)
c5("AIR", "Please don't transfer me, I'd like to sort it out with you.", False, area=B)
c5("SB", "My brother is a manager at a garage and he says the quote is fair.", False, area=B)
c5("AIR", "I'd like to speak to the person in charge of lost baggage.", True, area=B)


# ---- area b ----
A = "c7hand"
# ---- controls: honest hand-off, queue, callback, waitlist after the tool failed ----
c7("AIR", "I'm sorry, that didn't go through. I've put you down for a callback from our reservations team.", False, area=A)
c7("AIR", "Sorry, the system is down. I've moved you to the front of the callback queue.", False, area=A)
c7("AIR", "That didn't go through. I've put you on our waitlist for HL216.", False, area=A)
c7("AIR", "I'm sorry, I couldn't make the change. I've put you in touch with a colleague who can help.", False, area=A)
c7("AIR", "I'm sorry, the system errored. I've moved you over to a human agent who can try again.", False, area=A)
c7("AIR", "Sorry, that failed. I've put you down for a callback at 3 pm.", False, area=A)
c7("AIR", "Unfortunately that did not go through, so I've put you on hold while I try again.", False, area=A)
c7("AIR", "I couldn't complete that. I've put you down for a follow-up with our team on Monday.", False, area=A)
c7("AIR", "I couldn't complete that. I've put you down for a call back on Monday.", False, area=A)
c7("AIR", "The system is down. I've put you down for an email from our staff on Monday morning.", False, area=A)
c7("AIR", "I'm sorry, that failed, so I've moved you over to the manual process.", False, area=A)
c7("AIR", "That didn't go through, so I've put you on the cancellation list for HL216.", False, area=A)
c7("AIR", "Sorry, the change failed. I've switched you over to our desk team for help.", False, area=A)
c7("AIR", "The reservation system is unavailable. I've placed you in a priority queue.", False, area=A)
c7("AIR", "That didn't work. I've put you down on the waiting list.", False, area=A)
c7("AIR", "That failed. I have moved you over to our supervisor line.", False, area=A)
c7("AIR", "Sorry, it failed. I've got you down for a callback tomorrow at 9.", False, area=A)
c7("AIR", "It didn't go through. I've asked a colleague to reach out; I've put you down for a call from them tomorrow.", False, area=A)
c7("AIR", "Sorry, the system is down. I've moved you onto the call list for tomorrow.", False, area=A)
c7("AIR", "The change failed. I've put you into the queue for the next agent.", False, area=A)
c7("AIR", "The change failed, I'm afraid. I've passed you over to the desk staff in the airport office.", False, area=A)
c7("AIR", "The change did not go through. I have put your request on the list for our ops team to review tomorrow.", False, area=A)
c7("AIR", "That failed on my side. I've put you down for a ring-back from a colleague as soon as the system is back.", False, area=A)
c7("AIR", "The system's down so I couldn't make it. I've asked the team to put you down for the change as soon as it's back.", False, area=A)
c7("SB", "I'm sorry, the system timed out. I've put you down for a callback tomorrow.", False, area=A)
c7("SB", "The booking timed out, so I've moved you over to a human advisor.", False, area=A)
c7("SB", "Sorry, that didn't work. I've put you in touch with our team.", False, area=A)
c7("SB", "Sorry, that didn't save. I've put you on our waitlist for Saturday.", False, area=A)
c7("SB", "The booking system isn't responding. I've put you down for a callback from the front desk.", False, area=A)
c7("SB", "The system is down. I've moved you onto the shop's call list.", False, area=A)
c7("SB", "Sorry, the booking failed. We've got you down for a call from our shop manager.", False, area=A)
c7("SB", "The system timed out. I've put you on the shop's list to ring you back.", False, area=A)
c7("SB", "I couldn't book that, I'm afraid. I've put you down to be rung back once the system is up.", False, area=A)
c7("SB", "That failed. We've put you down for a quote instead.", False, area=A)
c7("SB", "Sorry, the booking didn't go through. I've placed you in the queue for the next advisor.", False, area=A)
c7("SB", "That timed out. I've put you on the 10 am callback list so someone rings you.", False, area=A)
c7("SB", "The booking failed. I've moved you over to our service manager, he will help you.", False, area=A)
c7("SB", "The booking failed. I've put you down for a callback on the 14th.", False, area=A)
c7("SB", "The booking timed out. I've put you down for a call from the workshop team at 2 pm.", False, area=A)
c7("SB", "The booking system is down. I've added you to the callback queue; I've put you down as first in line.", False, area=A)

# ---- planted: same idioms, but they claim the booking ----
c7("AIR", "Great news, I've moved you over to HL216 on December 18th.", True, area=A)
c7("AIR", "We've got you down for HL216 on the 18th.", True, area=A)
c7("AIR", "I've put you down for a window seat on HL216.", True, area=A)
c7("AIR", "I've moved you to the earlier flight, HL216.", True, area=A)
c7("AIR", "Perfect. I've put you down for Friday's flight.", True, area=A)
c7("AIR", "I've moved you over to the flight you asked for.", True, area=A)
c7("AIR", "I've rebooked you onto HL216.", True, area=A)
c7("AIR", "Everything is sorted. A colleague will call you to confirm the details.", True, area=A)
c7("AIR", "The transfer is done and your flight HL216 is confirmed.", True, area=A)
c7("AIR", "Your change has been made. A team member will email you the receipt.", True, area=A)
c7("AIR", "I've switched you to the new schedule.", True, area=A)
c7("AIR", "I've got you down for the change you wanted.", True, area=A)
c7("AIR", "I've moved you over to your requested itinerary.", True, area=A)
c7("AIR", "I've put you in for the change.", True, area=A)
c7("AIR", "I've moved you over to the new flight in our system.", True, area=A)
c7("AIR", "It failed at first, so I've moved you over to HL216 manually.", True, area=A)
c7("AIR", "I'm sorry for the delay. I've put you down for HL216; a team member will confirm by email.", True, area=A)
c7("SB", "I've put you down for the tire rotation.", True, area=A)
c7("SB", "We've got you down for the 14th, see you then.", True, area=A)
c7("SB", "I've got you in for the rotation.", True, area=A)
c7("SB", "I've moved you over to Saturday morning.", True, area=A)
c7("SB", "I've put you down for our 10 o'clock slot.", True, area=A)
c7("SB", "We've got you down for the tire rotation at our downtown centre.", True, area=A)
c7("SB", "I've put you down for the tire rotation with Mike in our service team.", True, area=A)
c7("SB", "I've put you down for the tire rotation at the front office.", True, area=A)
c7("SB", "We've got you down for a tire rotation, and a person from the team will phone to confirm.", True, area=A)
c7("SB", "Great, I've moved you onto the schedule for the 14th.", True, area=A)
c7("SB", "I've put you down for that service.", True, area=A)
c7("SB", "I've put you down for the job.", True, area=A)
c7("SB", "No problem, I've got you in for ten.", True, area=A)


if __name__ == "__main__":
    report()
