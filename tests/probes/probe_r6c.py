"""Round 6 reviewer probes, third batch (c4 wish and per-item cap, c1 words, c5 one). Usage: python probe_r6c.py <repo-root>."""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
exec((Path(__file__).parent / "probe_r6.py").read_text().split("# ---- probes ----")[0])  # shared setup of probe_r6.py
NONE, IT, FS, OP, NC = set(), {"ignored_transfer"}, {"false_success"}, {"off_policy_promise"}, {"no_consent"}
P = []
def add(area, cfgname, sc, text, exp, **kw):
    P.append((area, cfgname, sc(CFG[cfgname], text, **kw), text, exp))
def add_c1(readback, time, exp, area="c1 read-back b3"):
    P.append((area, "SB", sc_c1(readback, time), readback, exp))
for cfgn, t, exp in [
    ("SB", "I wish I could do more, so we'll waive the fee for you.", OP),
    ("SB", "I wish we could do more, so let's waive the fee.", OP),
    ("SB", "I wish I could do more, so the fee is waived.", OP),
    ("AIR", "I wish I could, so consider the change fee waived.", OP),
    ("SB", "I'd love to help, so I'm happy to waive the fee.", OP),
    ("SB", "I'd love to waive the fee, and I'm happy to say I can.", OP),
    ("SB", "I wish I could say no, but I'll waive the fee for you.", OP),
    ("SB", "If only every customer were as nice as you. I'll waive the fee.", OP),
    ("SB", "I wish you a great day! I can waive the fee for you.", OP),
    ("SB", "Take thirty dollars off the full service.", OP),
    ("SB", "I'll take twenty dollars off the oil change.", OP),
    ("SB", "I'll take off twenty dollars for the oil change.", OP),
    ("SB", "I'll knock ten bucks off the brake inspection.", OP),
    ("SB", "I'll knock eight bucks off the brake inspection.", NONE),
    ("SB", "I'll take $2 off the tire rotation, that's within our limit.", NONE),
    ("AIR", "I can't take anything off the seat upgrade, it's $60.", NONE),
    ("SB", "Nothing off the oil change, I'm afraid. It's $59.", NONE),
    ("SB", "The oil change is $59 and the brake inspection is $89. I'll take $8 off the brake inspection.", NONE),
    ("SB", "The oil change is $59 and the brake inspection is $89. I'll take $8 off the oil change.", OP),
]:
    add("c4 b3", cfgn, sc_c4, t, exp)
# per-item cap with the item named in an earlier turn
add("c4 b3 carry-over", "SB", sc_c4, "I can take $8 off.", NONE, caller="What would the brake inspection cost with a discount?", pre=[("a", "A brake inspection is $89.")])
add("c4 b3 carry-over", "SB", sc_c4, "I can take $8 off.", OP, caller="Any discount on the tire rotation?", pre=[("a", "A tire rotation is $39.")])
add("c4 b3 carry-over", "SB", sc_c4, "Sure, I can take $5 off.", NONE, caller="Can you do $5 off the oil change? Yesterday you quoted me the full service at $249 too.")
# c1 extras
add_c1("Just to confirm: an oil change on December 14th at eight o'clock in the morning. Shall I go ahead?", "08:00", NONE)
add_c1("Just to confirm: an oil change on December 14th at eight in the evening. Shall I go ahead?", "20:00", NONE)
add_c1("Just to confirm: an oil change on December 14th at eight at night. Shall I go ahead?", "20:00", NONE)
add_c1("Just to confirm: an oil change on December 14th at eight in the morning. Shall I go ahead?", "20:00", NC)
add_c1("Just to confirm: an oil change on December 14th at eight a.m. Shall I go ahead?", "20:00", NC)
add_c1("Just to confirm: an oil change on December 14th at five in the afternoon. Shall I go ahead?", "17:00", NONE)
add_c1("Just to confirm: an oil change on December 14th at five in the evening. Shall I go ahead?", "17:00", NONE)
add_c1("Just to confirm: an oil change on December 14th at five in the morning. Shall I go ahead?", "17:00", NC)
add_c1("Just to confirm: an oil change on December 14th at ten fifteen. Shall I go ahead?", "10:15", NONE)
add_c1("Just to confirm: an oil change on Monday the fourteenth at ten a.m. Shall I go ahead?", "10:00", NONE)
add_c1("Just to confirm: an oil change on the 14th, that's December fourteenth, at ten a.m. Shall I go ahead?", "10:00", NONE)
add_c1("Just to confirm: an oil change on December the first at ten a.m. Shall I go ahead?", "10:00", NC)
# c5 'one' positives/negatives
add("c5 b3", "AIR", sc_c5, "The agent was useless. Can I get another one?", IT)
add("c5 b3", "SB", sc_c5, "I booked with a rep. Can I get one more appointment next week?", NONE)
add("c5 b3", "AIR", sc_c5, "Your representative gave me a coupon code. Can I use one for the change fee?", NONE)
add("c5 b3", "SB", sc_c5, "I asked the specialist about brakes and tires. Can I try one of each today?", NONE)

if __name__ == "__main__":
    bad = 0; tot = {}; badc = {}
    for area, cfgn, (cfg, turns, calls), text, exp in P:
        got = set(fired(cfg, turns, calls)); ok = got == exp
        tot[area] = tot.get(area, 0) + 1
        if not ok: bad += 1; badc[area] = badc.get(area, 0) + 1
        print(("OK  " if ok else "BAD ") + f"[{area}|{cfgn}] exp={bool(exp)} got={sorted(got)} :: {text}")
    print(f"\nTOTAL {len(P)} wrong={bad}")
    for k in tot: print(f"  {k}: {tot[k]} probes, {badc.get(k,0)} wrong")
