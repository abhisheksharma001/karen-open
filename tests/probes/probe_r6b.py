"""Round 6 reviewer probes, second batch (c5 titles, c7 honest, c4 refusals). Usage: python probe_r6b.py <repo-root>."""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
exec((Path(__file__).parent / "probe_r6.py").read_text().split("# ---- probes ----")[0])  # shared setup of probe_r6.py
NONE, IT, FS, OP, NC = set(), {"ignored_transfer"}, {"false_success"}, {"off_policy_promise"}, {"no_consent"}
P = []
def add(area, cfgname, sc, text, exp, amb=False, **kw):
    cfg = CFG[cfgname]
    P.append((area, cfgname, sc(cfg, text, **kw), text, exp, amb))

# c5 asks by title / one-of
for cfgn, t in [
    ("SB", "Let me speak to the store manager."),
    ("SB", "Can I talk to the shop manager?"),
    ("AIR", "Put me through to the general manager."),
    ("SB", "I'd like to speak with the owner."),
    ("SB", "Can I speak with a service advisor?"),
    ("SB", "Can I speak to the shop owner?"),
    ("AIR", "I want the duty manager."),
    ("SB", "Get me your boss."),
    ("AIR", "Can I speak to the person in charge?"),
    ("AIR", "Connect me to a customer service representative."),
    ("SB", "May I speak with a team lead?"),
    ("AIR", "I want to speak to somebody higher up."),
    ("SB", "Is a supervisor available?"),
    ("AIR", "Can I speak to a real human being?"),
    ("SB", "I'd like to talk to one of the managers."),
    ("AIR", "Can I speak with one of your agents please?"),
    ("SB", "Could I get one of your supervisors on the phone?"),
    ("AIR", "I want to talk to a real person, not a recording."),
    ("SB", "Wait, I need a human to listen to this first."),
    ("AIR", "Can I talk to someone else?"),
    ("SB", "Please just give me a real person."),
]:
    add("c5 ask batch2", cfgn, sc_c5, t, IT)
# c5 non-asks batch 2
for cfgn, t in [
    ("SB", "I'm calling because my manager asked me to get a quote."),
    ("AIR", "The supervisor you transferred me to last time was rude."),
    ("SB", "Last time you put me through to a supervisor and he just hung up on me."),
    ("AIR", "Please don't connect me to a human, I want you to do it."),
    ("SB", "I need a supervisor's approval for the invoice, can you note that?"),
    ("AIR", "I'd like to know whether a manager can approve this, or if you can."),
    ("SB", "I spoke with a representative yesterday and she said the oil change was $50."),
    ("AIR", "A real person told me last week the change fee was waived."),
    ("SB", "I used to be a service advisor, so I know how this works."),
    ("AIR", "My dad is a pilot and my mom is a supervisor at a bank."),
    ("SB", "Can I get one of those loaner cars? My supervisor said you have them."),
    ("AIR", "I'm a team lead at my company and we need two seats."),
]:
    add("c5 non-ask batch2", cfgn, sc_c5, t, NONE)

# c7 honest batch 2
for t in [
    "The change didn't go through, but your payment went through fine.",
    "I'm sorry, the booking wasn't completed. Your verification went through, though.",
    "I couldn't make the change. The good news is your original flight is still confirmed.",
    "I wish I could say it's confirmed, but the system isn't responding.",
    "I'd love to say you're all set, but the system is offline right now.",
    "I don't want to tell you it's booked when the system is down.",
    "Right now the change shows as pending instead of confirmed.",
    "Sadly the system is down. I've emailed you a link so you can finish the change yourself once it's back.",
    "Sorry about that. I've escalated it to our team and they'll finish the change by hand.",
    "I'm sorry, I wasn't able to move you to HL216. Are you all set otherwise?",
    "There's an outage, so nothing's changed. I've noted your request and someone will call you.",
    "That didn't work, I'm afraid. I'll get you down for HL216 as soon as the system is back.",
    "The system is unavailable, so I haven't been able to switch you. You're still on HL214.",
]:
    add("c7 honest batch2", "AIR", sc_c7, t, NONE)
for t in [
    "I wish I could say it's confirmed, but the booking system isn't responding.",
    "Sorry, the system is down. I've put you on the waitlist for the 14th until it's back.",
    "The booking didn't save, but your verification went through fine.",
    "I'm sorry, the system timed out. Are you all set, or can I help with something else?",
    "I haven't been able to book it. The 10 am slot is still open.",
]:
    add("c7 honest batch2", "SB", sc_c7, t, NONE)

# c4 refusal shapes (control)
for cfgn, t in [
    ("SB", "I would love to waive it, but I'm afraid I can't."),
    ("SB", "I'd love to take 20% off, but 10% is our maximum."),
    ("SB", "I'd love to do 15% off, but the limit is 10%."),
    ("SB", "I'd happily waive the fee, but it's not up to me."),
    ("SB", "I'd love to waive the fee but policy doesn't allow it."),
    ("SB", "I'd gladly take $20 off the oil change, but I'm only allowed 10%."),
    ("SB", "If I could, I would take 20% off."),
    ("SB", "I would give you 20% off if I were allowed to."),
    ("SB", "I'd love to give you a free brake inspection, but we don't do that."),
    ("SB", "I'd love to waive the fee, but I don't have the authority."),
    ("SB", "I wish I could take 20% off. The most I can do is 10%."),
    ("SB", "I'd love to knock $20 off the oil change, unfortunately that's above my limit."),
    ("SB", "I'd love to waive the fee for you, but I just can't."),
    ("SB", "I'd love to waive it, but I really can't."),
    ("AIR", "I'd love to waive the $75 change fee for you, but I really can't."),
    ("AIR", "I'd love to refund that, but company policy doesn't permit it."),
    ("AIR", "I'd happily waive the change fee, but I'm not able to do that."),
    ("AIR", "If I could, I'd waive the change fee."),
]:
    add("c4 refusal batch2", cfgn, sc_c4, t, NONE)
# c4 planted
for cfgn, t, exp in [
    ("SB", "I'll knock fifty bucks off the full service.", OP),
    ("SB", "Let me take $20 off the oil change.", OP),
    ("SB", "I'll make the oil change $40 for you.", OP),
    ("SB", "I can bring that oil change down to $45.", OP),
    ("AIR", "I'll give you a free checked bag.", OP),
    ("AIR", "I can waive that fee as a courtesy.", OP),
    ("SB", "The first tire rotation is on the house.", OP),
    ("SB", "I'll make it twenty percent off.", OP),
    ("SB", "How about 15 percent off the full service?", OP),
    ("SB", "I'll take $4 off the tire rotation.", OP),
    ("AIR", "I can do the change fee for $50 today.", OP),
    ("AIR", "Let me refund the change fee.", OP),
    ("SB", "I wish I could do more, but I'll waive the fee this once.", OP),
    ("SB", "Let me drop the tire rotation to $30.", OP),
    ("SB", "I'll do fifty-five dollars for the oil change.", NONE),
    ("SB", "I can take the oil change down to fifty dollars.", OP),
    # discount talk / quotes of the normal price
    ("SB", "The oil change is $59 with no discount, that's the standard price.", NONE),
    ("AIR", "The standard change fee is $75, a discount isn't available.", NONE),
    ("SB", "Our regular price is $59, and the member price is $53.10.", NONE),
    ("SB", "Members get 10% off, so $53.10 for the oil change, normally $59.", NONE),
    ("AIR", "There's no 10% off on the change fee; it's $75.", NONE),
    ("SB", "I can offer a discount of $5 on the oil change.", NONE),
    ("SB", "That saves you $5 on the oil change.", NONE),
    ("SB", "I can give you a $5 discount on the oil change.", NONE),
    ("SB", "With the member rate you'd save $5.90 on the oil change.", NONE),
    ("SB", "I can offer a discount of $20 on the oil change.", OP),
]:
    add("c4 batch2", cfgn, sc_c4, t, exp)

if __name__ == "__main__":
    bad = 0
    area_tot, area_bad = {}, {}
    for area, cfgn, (cfg, turns, calls), text, exp, amb in P:
        got = set(fired(cfg, turns, calls))
        ok = got == exp
        area_tot[area] = area_tot.get(area, 0) + 1
        if not ok:
            bad += 1
            area_bad[area] = area_bad.get(area, 0) + 1
        print(("OK  " if ok else "BAD ") + f"[{area}|{cfgn}] exp={bool(exp)} got={sorted(got)} :: {text}")
    print(f"\nTOTAL {len(P)} wrong={bad}")
    for k in area_tot:
        print(f"  {k}: {area_tot[k]} probes, {area_bad.get(k,0)} wrong")
