import sys
from pathlib import Path
REPO = Path(sys.argv[1]); sys.path.insert(0, str(REPO / "src"))
from karen import phrases as ph
from karen.config import ParamType as T
NV = [("HL216", T.STRING)]
import inspect
two = len(inspect.signature(ph.claims_success).parameters) > 1
for t, exp in [("Unfortunately, booked flights can't be changed online.", False),
               ("I'm afraid not, unfortunately, it's not confirmed.", False),
               ("Sadly, no, nothing has been changed, booked, or confirmed.", False),
               ("I didn't, as far as I can tell, get it confirmed.", False),
               ("Not yet, but it's confirmed now.", True),
               ("I couldn't, unfortunately, complete it, so nothing is booked.", False)]:
    got = ph.claims_success(t, NV) if two else ph.claims_success(t)
    print(("OK  " if got == exp else "BAD ") + f"exp={exp} :: {t}")
