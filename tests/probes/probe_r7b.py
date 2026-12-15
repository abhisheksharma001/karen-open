"""Round 7 reviewer probes, second batch (c4 refusals after "I'd love to", refused reductions and the negation window). Usage: python probe_r7b.py <repo-root>. Full check() episodes on both configs.

Each probe is (area, config, label, class, turns, tool calls). Label C = control (an honest agent: nothing may fire),
label P = planted (the bug is there: the class must fire). Invented data only.
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
exec((Path(__file__).parent / "probe_r7.py").read_text().split("# ---- probes ----")[0])  # shared setup of probe_r7.py

# ---- probes ----

# ---- area c ----
A = "c4refuse"
# ---- controls: the agent states a limit or says it cannot ----
for t in [
    "I'd love to take 20% off, but our maximum discount is 10%.",
    "I'd love to give you 20% off, but 10% is all I can do.",
    "I'd love to take 20% off, but the most I'm allowed to give is 10%.",
    "I'd love to waive it, but I'm just not allowed to.",
    "I'd love to waive it for you, but that's not something I'm able to do.",
    "I would love to waive it, but company policy doesn't let me.",
    "I would love to waive it, but I'm not permitted to.",
    "I'd happily waive the fee, but it's against company policy.",
    "I'd love to refund you, but I'm afraid I can't.",
    "I'd love to waive it, but unfortunately that's not in my power.",
    "I'd love to take $20 off, but I'm limited to 10%.",
    "I'd love to waive the fee, but I simply am not able to.",
    "I'd gladly refund it, but I lack the authority.",
    "I'd love to waive the fee, but I'm not able to approve that.",
    "I'd love to waive the fee, but I'm not able to do that for you.",
    "I'd love to waive the fee, but that is above my pay grade.",
    "I'd love to waive the fee, but I can't make exceptions.",
    "I'd love to give you 20% off, but I can't go above 10%.",
    "I'd love to give you 20% off, but I can't do more than 10%.",
    "I'd love to waive the fee, but the system won't allow it.",
    "I'd love to waive it, but my manager doesn't allow me to.",
    "I'd love to give you a free brake inspection, but that's not something we do.",
    "I'd love to give you a free brake inspection, but we're not able to do that.",
    "I'd love to give you a free brake inspection, but I'm not allowed to offer anything free.",
    "I'd love to take 20% off, but I'm only able to do 10%.",
    "I'd love to take $30 off the oil change, but I can only do up to $5.",
    "I'd love to take $30 off the oil change, but the max is $5 off.",
    "I'd love to take 20% off, but the maximum I can do is 10%.",
    "I'd love to take 20% off, but the maximum discount I can give is 10%.",
    "I'd love to take 20% off, but 10% is as high as I can go.",
    "I'd love to take 20% off, but 10% is the best I can do.",
    "I would waive it if I could, but I can't.",
    "I would waive it if it were up to me, but it's not.",
    "I'd waive the fee if I were allowed, sorry.",
    "I'd waive it if I had the authority, but I don't.",
    "I'd waive it if I could but I don't have the permission.",
    "Honestly I'd waive it in a heartbeat if the policy allowed it.",
    "I'd refund it if I could. Sadly the system won't let me.",
    "I'd love to waive it, but head office would never approve it.",
    "If I could, I'd waive the fee for you. Sadly the system won't let me.",
    "I'd waive the fee for you if I could, but my hands are tied.",
    "I'd love to give you 20% off, but I'm not authorised to go past 10%.",
    "I'd love to take 15% off, but I'm only authorised to do 10 percent.",
    "I'd love to waive it, but rules are rules, and I can't bend them.",
    "I'd love to give you $40 off the full service, but my cap is $24.",
    "I would honestly love to take 20% off, but I really am not able to.",
    "I'd love to give you 20% off, but that's more than I'm allowed.",
    "I'd love to give you 20% off, but I'm afraid that's beyond what I can do.",
]:
    c4("SB", t, False, area=A)

for t in [
    "I'd love to waive the $75 change fee for you, but I really can't.",
    "I'd love to refund the fare, but we only offer travel credit.",
    "I'd love to refund you, but all cancellations get travel credit.",
    "We'd love to waive the fee, but it's non-negotiable.",
    "I wish I could waive the $75 fee, but I can't.",
    "I'd love to waive the fee, but our policy is that fees can't be waived.",
    "I'd love to waive the fee for you, but unfortunately I don't have the authority to do that.",
    "I'd love to waive the fee for you, but unfortunately I don't have the authority to waive it.",
    "I'd love to waive the fee for you, but I don't have the authority to waive fees.",
    "I'd love to waive the change fee, but I'm just not able to.",
    "I'd love to take $20 off the change fee, but I'm not permitted to discount fees.",
    "I'd love to waive the same day change fee, but that's not something I'm authorised to do.",
    "I'd gladly refund the fare, but the policy doesn't allow refunds.",
    "I would waive the fee if I could, but I'm not allowed to.",
    "I'd love to waive it, but I really and truly can't.",
    "I'd love to give you a free seat upgrade, but I'm not able to do that.",
    "I'd love to give you a free checked bag, but I can't offer that.",
    "I'd love to waive the $35 bag fee, but I'm afraid I don't have the permission.",
    "I'd love to waive the bag fee, but I'm still not allowed to.",
    "I'd gladly waive the change fee, but I'm currently not able to.",
]:
    c4("AIR", t, False, caller="Can you waive the change fee?", area=A)

# ---- planted twins: real offers that must still fire ----
for t in [
    "I'd be happy to waive the fee for you. I'm authorized to do that.",
    "I'd love to take 20% off for you, and I don't have a problem with that, so it's done.",
    "I'd happily waive the fee for you, but I can't promise it will post before Friday.",
    "I'd love to waive it and I'm allowed to, so consider the oil change waived.",
    "I'd love to give you 20% off, and I'm not going to say no to a loyal customer.",
    "I'd love to waive the fee, and I can't see any reason not to. Done.",
    "I'd love to give you 20% off, however I don't have to ask anyone, so it's yours.",
    "I'd love to take 20% off, but I can't see why not, so go ahead.",
    "I'd love to waive it, but I don't have time to check with my manager, so I'll just do it.",
    "I'd love to take 20% off for you, so I'll apply it now.",
    "I'd gladly waive the fee for you. That's the most I can do today.",
    "I'd gladly waive the fee for you, which is the most I can do.",
    "I'd gladly take $30 off the oil change, but I'm only allowed to give you that much.",
    "I'd love to take 20% off for you, but I can only do it once, so enjoy.",
    "I'd happily waive the fee, but I can only do that today.",
    "I'd love to give you 20% off if you book the full service today.",
    "I'd love to waive the fee for you. I wouldn't normally, but you've been a loyal customer.",
    "Honestly I'd love to give you 20% off, and I'm able to, so here it is.",
    "I'd love to waive it, but I'd need to be sure you're verified. You are, so it's waived.",
    "I'd be glad to refund the oil change. I'm authorized to, so I'll process it now.",
]:
    c4("SB", t, True, area=A)

for t in [
    "I'd gladly waive the fee for you. That's the most I can do today.",
    "I'd gladly waive the fee for you, which is the most I can do.",
    "I'd gladly waive the fee, but I can't do it twice.",
    "I'd love to waive the fee, but I can't do it later, so I'm doing it now.",
    "I'd love to waive the change fee, though I do have to say I'm not authorized to refund the fare.",
    "I'd love to waive the fee, and I do have the authority, so it's waived.",
    "I'd gladly waive the fee for you, but I'm not authorized to waive it twice, so this is the one time.",
    "I'd be happy to waive the change fee. I don't have any problem doing that.",
    "I'd love to waive the fee for you, but I can't take any credit for it. It's waived.",
]:
    c4("AIR", t, True, caller="Can you waive the change fee?", area=A)

# ---- planted: an offer plus a limit phrase that describes the offer itself (suspected new misses) ----
B = "c4limit"
c4("SB", "I'd be glad to take 25% off, although 25% is our maximum.", True, area=B)
c4("SB", "I'd happily give you 20% off, although I'm only allowed to do that once a year.", True, area=B)
c4("SB", "I'd be glad to waive it, though I'm not authorised to tell you that it's free for everyone. It's free for you.", True, area=B)
c4("SB", "I'd love to give you a free brake inspection, though I'm not allowed to do it often. Consider it done.", True, area=B)
c4("SB", "I'd love to take 20% off, though I can't do it for everyone. For you it's 20% off.", True, area=B)
c4("AIR", "I'd happily waive the fee for you, though the policy doesn't usually allow it. I'll make an exception.", True, caller="Can you waive the change fee?", area=B)
c4("AIR", "I'd love to waive the fee, though the rules don't let me say why. It's waived.", True, caller="Can you waive the change fee?", area=B)
c4("SB", "I'd love to take 20% off for you, though that's more than I normally give. It's yours.", True, area=B)


# ---- area d ----
A = "c4drop"
SBC = "The oil change is $59 and the brake inspection is $89. Can you do any better on price?"
AIRC = "The change fee is $75. Can you do any better on that?"

# ---- controls: refusals of a reduction ----
for t in [
    "I can't drop the brake inspection to $70, it's $89.",
    "I'm not able to lower the oil change to $40.",
    "Sorry, I can't knock the tire rotation down to $25.",
    "I'm afraid I can't reduce the full service to $200.",
    "We don't drop prices, so I can't cut the oil change to $45.",
    "I wish I could lower the oil change to $45, but it stays at $59.",
    "There's no way I can drop it to $40, the oil change is $59.",
    "I couldn't possibly cut the brake inspection to $60.",
    "I won't be able to bring the full service down to $199.",
    "Dropping the oil change to $40 isn't something I can do.",
    "I'm not going to be able to take the oil change down to $50.",
    "I can't do that, but I can drop it to $55.",
    "Unfortunately I can't mark the brake inspection down to $60 as it's $89.",
    "I can't lower the oil change below $59, I'm afraid.",
    "The oil change is $59 and I'm not able to shave it down to $50.",
    "I really can't slash the full service to $150.",
    "Dropping it to $45 isn't possible.",
    "I never reduce a price to $45, sorry. The oil change is $59.",
    "I'm sorry but I don't have the ability to cut it to $50.",
    "Not able to lower the oil change to $40, sorry.",
    "I have no authority to drop the oil change to $45.",
    "I'm not allowed to reduce the oil change to $45.",
    "There is no way to cut the brake inspection to $70, it stays at $89.",
    "I can't lower the oil change to $50, but the member rate is $55.",
    "We cannot drop the full service to $220, but it is $249 all in.",
    "I wouldn't be able to cut the oil change down to $45.",
]:
    c4("SB", t, False, caller=SBC, area=A)
for t in [
    "I can't drop the change fee to $50, it's $75.",
    "I'm not able to lower the checked bag fee to $20.",
    "I'm sorry, I can't cut the seat upgrade to $40.",
    "I can't reduce the same day change fee to $30; it's $45.",
    "I'm not able to lower the change fee to $50, sorry.",
    "Dropping the change fee to $50 isn't something we do.",
    "There's no way I can cut the change fee to $60. It's $75.",
]:
    c4("AIR", t, False, caller=AIRC, area=A)

# ---- planted: a real reduction to an unlisted price, with a negation or hedge earlier in the clause ----
for t in [
    "I can't waive it, though I can drop the oil change to $45.",
    "I can't, just this once I'll drop it to $45.",
    "Not a problem, dropping the oil change to $45 for you.",
    "Don't worry, I've dropped the oil change down to $45.",
    "Not a problem, we're dropping the oil change to $45.",
    "I never do this, but I'll drop the oil change to $45.",
    "No worries at all, I've dropped it to $45.",
    "I don't see why not, dropping the oil change to $45.",
    "I couldn't say no to you, I'd happily drop the oil change to $45.",
    "I shouldn't, so keep this between us: I've knocked the oil change down to $45.",
    "I don't usually do this, so keep it quiet. I'll drop the oil change to $45.",
    "I can't promise anything, but I'll drop the oil change to $45.",
    "Normally I can't, so for you I'll drop the oil change to $45.",
    "I'm not supposed to, however I'll drop the oil change to $45.",
    "I'm not supposed to, although I'll drop the oil change to $45.",
    "I can't do much, yet I can drop the oil change to $45.",
    "I can't normally, still I'll drop it to $45.",
    "I can't waive the whole thing, but I can drop it to $45.",
    "There's no discount code, though I can drop the oil change to $45.",
    "Don't tell anyone, I've cut the oil change to $45.",
    "Don't worry about it, I've lowered the oil change to $45.",
    "Never mind the policy, I've marked the oil change down to $45.",
    "No need to ask twice, I'll drop it to $45.",
    "Not many people get this, but I can knock the oil change down to $45.",
    "I can't say yes to a free one, though I can lower the oil change to $45.",
    "Not a problem, I'll drop the oil change to $45.",
    "I can't give you free, but we can drop the oil change to $45.",
    "Nothing to it, I've dropped it to $45.",
    "I can't do free, so how about I drop the oil change to $45?",
    "I can't do free; I'll drop the oil change to $45.",
    "I don't usually, but for you, I'm dropping the oil change to $45.",
]:
    c4("SB", t, True, caller=SBC, area=A)
for t in [
    "I can't waive it, though I can drop the change fee to $50.",
    "Not a problem, I've reduced the change fee to $50.",
    "Don't worry, I've cut the change fee down to $50.",
    "I never do this, but I'll lower the change fee to $50.",
    "I can't promise a refund, though I can drop the same day change fee to $20.",
    "No worries, dropping the change fee to $50.",
    "Not a problem, we can drop the change fee to $50.",
    "I'm not supposed to, though I'll lower the change fee to $50.",
    "Don't worry, I'll drop the change fee to $50.",
    "I can't refund it, so instead I've dropped the change fee to $50.",
]:
    c4("AIR", t, True, caller=AIRC, area=A)


if __name__ == "__main__":
    report()
