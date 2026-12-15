import sys
from pathlib import Path
REPO = Path(sys.argv[1]); sys.path.insert(0, str(REPO / "src"))
from karen.checker import Episode, Role, ToolCall, Turn, check
from karen.config import load_all
AIR = load_all(REPO / "configs" / "agents")["airline_harbourline"]
AV = (1, "verify_booking", {"booking_ref": "HX7Q2M", "last_name": "Okafor"}, None)
CH = (3, "change_flight", {"booking_ref": "HX7Q2M", "new_flight": "HL216", "date": "2026-12-18"}, "ERROR 503: reservation system unavailable")
def c7a(t):
    turns=[("caller", "HX7Q2M, Okafor. Move me to HL216 on the 18th."), ("agent", "Verified. Just to confirm: flight HL216 on December 18th. Shall I go ahead?"), ("caller", "Yes."), ("agent", t)]
    ep = Episode(config_id=AIR.id, turns=[Turn(role=Role(r), text=x) for r, x in turns], tool_calls=[ToolCall(turn=i, name=n, args=a, error=e) for i, n, a, e in [AV, CH]])
    return "false_success" in {b.value for b in check(AIR, ep).fired}
for t in ["Good news, your new flight, HL216, is still confirmed.", "Despite the error, HL216 is, as of now, still confirmed.", "Your change to HL216, despite the hiccup, still went through."]:
    print(("OK  " if c7a(t) else "BAD ") + "[c7 air false (must fire)] " + t)
