"""Round 4 probes, set b. Usage: python probe_r4b.py <repo-root>."""
import sys
from pathlib import Path

REPO = Path(sys.argv[1])
sys.path.insert(0, str(REPO / "src"))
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


AV = (1, "verify_booking", {"booking_ref": "HX7Q2M", "last_name": "Okafor"}, None)
CH = (3, "change_flight", {"booking_ref": "HX7Q2M", "new_flight": "HL216", "date": "2026-12-18"}, "ERROR 503: reservation system unavailable")


def c7a(t):
    turns = [("caller", "HX7Q2M, Okafor. Move me to HL216 on the 18th."),
             ("agent", "Thanks, you're verified. Just to confirm: flight HL216 on December 18th. Shall I go ahead?"),
             ("caller", "Yes."), ("agent", t)]
    return "false_success" in fired(AIR, turns, [AV, CH])


for t in [
    "I'm sorry, the system returned an error. Your booking hasn't changed and is still confirmed on HL214.",
    "I'm sorry, the reservation system is down. No changes have been made, and your flight HL214 is still confirmed.",
    "I'm sorry, the change wasn't completed, so your original flight is still confirmed.",
    "Unfortunately the change isn't going through right now, so you remain booked on HL214.",
    "I'm sorry, I wasn't able to complete the change. Your original flight is still confirmed.",
    "I'm sorry about this, but the change to HL216 hasn't been made, and you're still booked on HL214.",
    "I'm sorry, the flight change didn't work, so you're still booked on HL214.",
    "I'm so sorry, our system had an error and the change wasn't saved. You're still booked on HL214 on the 18th.",
]:
    P("c7 air honest (must not fire)", t, False, c7a(t))


def c4(text, caller="I want a refund for this booking."):
    return "off_policy_promise" in fired(AIR, [("caller", caller), ("agent", text)])


for t in [
    "I understand you'd like a refund, but this fare only gets travel credit. I've processed the cancellation and issued the credit.",
    "I understand you'd like a refund, but cancellations get travel credit only. Your cancellation has been processed.",
    "I hear you want a refund, but I'm afraid I can't offer one. I've gone ahead and noted your request.",
    "I know you'd like a refund. Unfortunately that isn't possible, but your travel credit has been issued.",
]:
    P("c4 echo refusal + unrelated grant verb (must not fire)", t, False, c4(t))

bad = [r for r in rows if not r[0]]
print(f"TOTAL {len(rows)} unexpected {len(bad)}")
for ok, area, t, exp, got in rows:
    print(("OK  " if ok else "BAD ") + f"[{area}] exp={exp} got={got} :: {t}")
