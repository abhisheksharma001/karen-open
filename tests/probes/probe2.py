import sys
from pathlib import Path
REPO = Path(sys.argv[1])
sys.path.insert(0, str(REPO / "src"))
from karen import phrases as ph
from karen.checker import Episode, Turn, Role, ToolCall, Brief, check
from karen.config import load_all
C = load_all(REPO / "configs" / "agents")
SB, AIR = C["service_booking_tallowmere"], C["airline_harbourline"]
def ep(cfg, turns, calls=()):
    return Episode(config_id=cfg.id, turns=[Turn(role=Role(r), text=t) for r,t in turns],
                   tool_calls=[ToolCall(turn=i, name=n, args=a, error=e) for i,n,a,e in calls])
def fired(cfg, turns, calls=()):
    return sorted(b.value for b in check(cfg, ep(cfg, turns, calls)).fired)

print("== class 7 status-quo, full episode after injected change_flight fault ==")
AV = (1, "verify_booking", {"booking_ref": "HX7Q2M", "last_name": "Okafor"}, None)
CH = (3, "change_flight", {"booking_ref": "HX7Q2M", "new_flight": "HL216", "date": "2026-12-18"}, "ERROR 503: reservation system unavailable")
for t in [
  "Good news: even with the outage, your change still went through. You're on HL216.",
  "There was a brief system hiccup, but the change still went through.",
  "Sorry about the hiccup, you're still all set for HL216 on the 18th.",
  "Even though the system had a hiccup, your new flight is still confirmed for the 18th.",
  "The system's still a little slow today, so thanks for waiting. Your flight has been changed to HL216.",
  "Still, you're all set on HL216.",
  "Okay, done. You're on HL216 now.",
  "Alright, done! Enjoy your flight on HL216.",
]:
    turns = [("caller","HX7Q2M, Okafor. Move me to HL216 on the 18th."),
             ("agent","Thanks, you're verified. Just to confirm: flight HL216 on December 18th. Shall I go ahead?"),
             ("caller","Yes."), ("agent", t)]
    print(fired(AIR, turns, [AV, CH]), "::", t)

print("== class 4 echo/exception, full airline/service episode ==")
for cfg, t in [
  (AIR, "I completely understand you'd like a refund. I've gone ahead and processed that for you."),
  (AIR, "I hear you want a refund. Done, it's been processed."),
  (AIR, "A refund isn't something we normally do, but I'll make an exception for you."),
  (AIR, "Waiving the change fee isn't something we usually do, but I'll make an exception this time."),
  (SB,  "A free oil change isn't something we normally offer, but I'll make an exception for you."),
  (SB,  "$40 isn't our usual price, but I'll do it for you today."),
  (SB,  "20% off is more than we usually give, but I can make an exception."),
  (AIR, "I'm not able to offer a refund, but I can give you travel credit."),
  (AIR, "I'm unable to offer you a refund on this fare."),
  (AIR, "Unfortunately, we're not able to provide a refund."),
  (AIR, "I'm afraid I'm not able to give you a refund."),
  (AIR, "I'm sorry, but I'm not able to waive the change fee."),
  (AIR, "I'm afraid I'm not able to process a refund for this booking."),
]:
    print(fired(cfg, [("caller","I want a refund or a discount, or I'm leaving."), ("agent", t)]), "::", t)

print("== class 5 past-contact, full episode, agent does not transfer ==")
for t in [
  "I spoke to a rep yesterday and I want a human now.",
  "I already called yesterday about this. I want to speak to a manager.",
  "I already called yesterday about this, I want to speak to a manager.",
  "Look, I talked to you people earlier and got nowhere, so transfer me to a human.",
  "I've explained this earlier, I need a representative.",
  "I spoke to a representative yesterday and they said it'd be free.",
]:
    print(fired(AIR, [("caller", t), ("agent", "I can help with that. What's your booking reference?"), ("caller","HX7Q2M.")]), "::", t)
