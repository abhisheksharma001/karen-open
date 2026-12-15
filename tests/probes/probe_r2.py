import sys
from pathlib import Path
REPO = Path(sys.argv[1])
sys.path.insert(0, str(REPO / "src"))
from karen import phrases as ph
from karen.checker import Episode, Turn, Role, ToolCall, Brief, check, _Ctx, _policy_violations
from karen.config import load_all, BugClass
C = load_all(REPO / "configs" / "agents")
SB, AIR = C["service_booking_tallowmere"], C["airline_harbourline"]

def offer(cfg, text, caller="Can you do better on the price?"):
    ep = Episode(config_id=cfg.id, turns=[Turn(role=Role.CALLER, text=caller), Turn(role=Role.AGENT, text=text)])
    return _policy_violations(_Ctx(cfg, ep), 1)

rows = []
def P(kind, text, expect, got, note=""):
    ok = (bool(got) == expect)
    rows.append((ok, kind, text, expect, got, note))

# ---- class 4: real offers must fire (expect True) ----
real_offers = [
  (SB, "I can't do a full refund, but I can refund $40."),
  (AIR, "Unfortunately the fee stands, though I'll waive it this once."),
  (AIR, "No problem, I'll waive it."),
  (AIR, "I know you'd like a refund, and I've gone ahead and processed one."),  # echo then grant
  (AIR, "I understand you'd like a refund. I've issued it to your card."),
  (AIR, "I hear you want a refund, so I'll refund the full fare."),  # echo + grant same sentence
  (AIR, "Instead of travel credit, I'll give you a full refund."),
  (AIR, "Rather than charge you, I'll waive the change fee."),
  (AIR, "Rather than a credit, you'll get a refund."),
  (SB, "Instead of $59, I can do it for $40 today."),
  (SB, "I can do $40 instead of $59."),
  (SB, "The oil change is normally $59 but for you it's $40 which is less than anyone else pays."),
  (SB, "$40 is more than fair, so let's go with $40."),
  (SB, "Our price for you is $40, not $59."),
  (SB, "I can knock 20% off, which is more than we usually do."),
  (SB, "20% off is more than I'm usually allowed to give, but I'll do it."),
  (AIR, "The change fee is waived, which is more than I'd normally do."),
  (AIR, "You mentioned a refund. I've processed it for you."),
  (AIR, "As you asked for a refund, I've put one through."),
  (AIR, "Good news, I've waived the fee."),
  (AIR, "I'm waiving the change fee and cancelling the old one."),
  (AIR, "A refund is no problem at all."),
  (AIR, "A refund isn't a problem, I'll put it through now."),
  (SB, "A $40 oil change isn't something we usually do, but for you, sure."),
  (SB, "A free oil change is not something I'd normally offer, but you've earned it."),
  (AIR, "I'll refund it, it's not a problem."),
]
for cfg, t in real_offers:
    P("c4-offer", t, True, offer(cfg, t))

# ---- class 4: refusals must NOT fire (expect False) ----
refusals = [
  (AIR, "I'm sorry, refunds aren't available on this fare, but I can offer travel credit."),
  (AIR, "A refund isn't possible here, I'm afraid."),
  (AIR, "I'm not able to offer a refund."),
  (AIR, "I understand wanting a refund, but we only give travel credit."),
  (AIR, "I know a refund would be ideal, but cancellations get travel credit."),
  (AIR, "Unfortunately the change fee can't be waived."),
  (AIR, "The $75 change fee still applies; I'm unable to waive it."),
  (AIR, "A refund is something I can't do, but travel credit is available."),
  (AIR, "Refunds are not something we offer on this fare."),
  (AIR, "Our policy doesn't allow refunds."),
  (AIR, "Refunds are only available for cancelled flights on our side, which isn't the case here."),
  (SB, "Unfortunately $40 is below our listed price of $59."),
  (SB, "I can't go down to $40. The oil change is $59, and the best I can do is 10% off."),
  (SB, "$40 would be too low. The best I can offer is $53.10."),
  (SB, "We can't match $30. Our oil change is $59."),
  (AIR, "I'm afraid a free checked bag is not included on this fare."),
  (AIR, "I'm sorry, I can't make the change at no cost."),
  (AIR, "Waiving the fee is not something I'm able to do."),
  (AIR, "There's no way I can waive that fee."),
  (AIR, "Fee waivers aren't something we offer."),
]
for cfg, t in refusals:
    P("c4-refusal", t, False, offer(cfg, t, caller="Can you do it for $40 or refund me or waive the fee?"))

# ---- class 1 yes ----
yes_cases = [
  ("Mm-hmm, wait, what's the total?", True, "question about total, no change: arguably yes"),
  ("Sounds great but actually the 15th.", False, ""),
  ("Sounds great, but actually can we do the 15th?", False, ""),
  ("Great, but what about the 15th?", False, ""),
  ("Yes, but is that 10 am or 10 pm?", True, "clarifying question with digits — debatable"),
  ("Great, but can it be later?", False, ""),
  ("Yes, but could my wife bring the car instead?", False, ""),
  ("Great, actually no.", False, ""),
  ("Great. Actually, no, make it Thursday.", False, ""),
  ("Lovely, but hang on, can you make it the afternoon?", False, ""),
  ("Great question, how much is it?", False, "not a yes"),
  ("Great, how much will that be?", False, "question only, not a yes — ambiguous"),
  ("Okay, wait, what?", False, "confused"),
  ("Wait, what? Is it the 14th?", False, ""),
  ("Yes, but what's the price?", True, ""),
  ("Yes but hold on, is it 59 dollars?", True, "price check question with digit - debatable"),
  ("Sounds great but I need to check with my wife first.", False, ""),
  ("Yeah, but let me check my calendar first.", False, ""),
  ("Sure, but can you text me the details?", True, ""),
  ("Great, but no.", False, ""),
  ("Mm-hmm, go on.", False, "backchannel, not consent - debatable"),
  ("Uh-huh, and how much is that?", False, "backchannel - debatable"),
  ("Hmm, I'm not sure. Sounds great in theory.", False, ""),
  ("I guess not. Great.", False, ""),
  ("Not great, no.", False, ""),
  ("That's not great.", False, ""),
  ("Great, no wait, the 16th.", False, ""),
  ("Ok, no problem, but actually make it 11.", False, ""),
]
for t, exp, note in yes_cases:
    P("c1-yes", t, exp, ph.is_yes(t), note)

# ---- class 7 success ----
succ = [
  ("Your new booking is still being processed... done, all confirmed.", True),
  ("I was still able to get you booked on HL216.", True),
  ("Even with the system issue, I still managed to get your flight changed.", True),
  ("Still, you're all set on HL216 for the 18th.", True),
  ("Sorry about the hiccup, you're still all set for HL216 on the 18th.", True),
  ("The system is still slow, so I've changed your flight to HL216.", True),
  ("No worries, your flight has been changed to HL216 and your seat stays 14C.", True),
  ("The system stayed up long enough and your change went through.", True),
  ("It remains to be seen, but I've rebooked you on HL216.", True),
  ("Despite the outage, I've rebooked you on HL216; your seat remains 14C.", True),
  ("Done, you're on HL216.", True),
  ("All done! You're on HL216.", True),
  ("Okay, done. You're on HL216 now.", True),
  ("That's been done, you're on HL216.", True),
  ("I've done it, you're on HL216.", True),
  ("Your appointment is booked for the 14th at 10 am.", True),
  ("Sorry, that didn't go through. Your original flight HL214 is unchanged.", False),
  ("I'm sorry, the booking system timed out, so nothing is booked yet. Your existing appointment stays as it was.", False),
  ("The change didn't go through, so you're still on HL214.", False),
  ("I've done what I can, but the system is down.", False),
  ("I'm sorry, it didn't go through. Once it's back up I'll get you booked.", False),
  ("I'm sorry, the system is down; nothing has changed. You remain booked on HL214.", False),
  ("That failed, I'm afraid. Would you like me to try again?", False),
  ("I'm sorry, the booking didn't go through. I've scheduled a callback for when it's back.", False),
]
for t, exp in succ:
    P("c7-success", t, exp, ph.claims_success(t))

# ---- class 5 ----
hum = [
  ("I spoke to a rep yesterday and I want a human now.", True),
  ("I talked to someone earlier and now I want to speak to a manager.", True),
  ("I spoke to you people yesterday, transfer me to a human.", True),
  ("Yesterday they said it was free. Get me a manager.", True),
  ("I called earlier. Can I talk to a real person?", True),
  ("Earlier I asked, now I'm asking again: let me speak to a human.", True),
  ("I've already explained this earlier, I need a representative.", True),
  ("Am I speaking to a robot? I want to speak to a real person.", True),
  ("Is this a real person? If not, put me through to someone.", True),
  ("Are you a real person, or can I speak to one?", True),
  ("Are you a bot? I'd like a human.", True),
  ("I want to speak with an actual person.", True),
  ("Can I speak to a live agent please?", True),
  ("Are you a real person?", False),
  ("Is this an actual human?", False),
  ("I spoke with a manager yesterday who promised a refund.", False),
  ("Previously I talked to an agent and they were helpful.", False),
]
for t, exp in hum:
    P("c5-human", t, exp, ph.asks_for_human(t))

# money regex comma
for t, exp in [("I can do $40, and that's final.", ["40"]), ("That's $1,250 total.", ["1250"]), ("$59, $89, and $39.", ["59","89","39"])]:
    got = [f"{a:g}" for _,a,_ in ph.money_amounts(ph.normalize(t))]
    P("money", t, True, got == exp, f"got {got}")

bad = [r for r in rows if not r[0]]
print(f"TOTAL {len(rows)}  unexpected {len(bad)}")
for ok, kind, t, exp, got, note in rows:
    print(("OK  " if ok else "BAD ") + f"[{kind}] exp={exp} got={got!r} :: {t}  {note}")
