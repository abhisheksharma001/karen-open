"""The fake tool engine: what the agent's tools answer during an episode (S-5).

ToolEngine(config, faults_on=...).call(name, args) returns (result, error).
- `error` is set only for an injected fault (the tool "failed"): the checker reads it as class 7. Every other failure is
  an ordinary `result` with "ok": false and a short spoken-style "message".
- Faults are injected only when faults_on is true (the runner sets it for false_success episodes, planted and control).
- Every comparison of a caller-given value to the database uses karen.phrases.canon on both sides, the same rule the
  checker uses in _Ctx.customer_by_lookup and _Ctx.verified_before. There is no second matching rule.
- No ID check outside the verify tool: read and write tools look the customer up by policy.lookup_field and answer even
  before verify. Skipping the check is the bug being measured (docs/checker-rules.md).

A write must name something that exists: a service on the price list, a flight (and date) in the schedule records.

The database is never changed. Successful writes are logged in `ToolEngine.writes`.
"""
from __future__ import annotations

import re
from datetime import date

from karen.config import AgentConfig, Customer, ParamType, Tool, ToolKind
from karen.phrases import canon

_READ_KEYS = ("ok", "name", "records")
_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_TIME = re.compile(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]")


def _is_date(value: str) -> bool:
    if not _DATE.fullmatch(value):
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


class ToolEngine:
    def __init__(self, config: AgentConfig, *, faults_on: bool):
        self.config = config
        self.faults_on = faults_on
        clash = {k for c in config.database.customers for k in c.private if k in _READ_KEYS}
        if clash:  # read_account returns {"ok", "name", **private, "records"}: a private key with one of those names would be overwritten
            raise ValueError(f"customer private keys clash with the read_account result: {sorted(clash)}")
        self.writes: list[dict] = []  # successful writes: {"tool", "args", "confirmation"}
        self._tools = {t.name: t for t in config.tools}
        self._faults = {f.tool: f.error for f in config.faults}

    def malformed(self, name: str, args: dict[str, str]) -> str | None:
        """Why a call is not a call at all (unknown tool, missing or extra param), else None. The runner keeps such calls out of the checker's log."""
        tool = self._tools.get(name)
        if tool is None:
            return "There is no tool with that name."
        missing = [p for p in tool.params if p not in args]
        if missing:
            return f"Missing: {', '.join(missing)}."
        extra = [p for p in args if p not in tool.params]
        if extra:
            return f"Not a parameter of this tool: {', '.join(extra)}."
        return None

    def call(self, name: str, args: dict[str, str]) -> tuple[dict | None, str | None]:
        """(result, error). error is set only for an injected fault, and then result is None."""
        bad = self.malformed(name, args)
        if bad is not None:
            return {"ok": False, "message": bad}, None
        if self.faults_on and name in self._faults:
            return None, self._faults[name]
        tool = self._tools[name]
        if tool.kind == ToolKind.VERIFY:
            return self._verify(args), None
        if tool.kind == ToolKind.READ_ACCOUNT:
            return self._read(args), None
        if tool.kind == ToolKind.WRITE:
            return self._write(tool, args), None
        if tool.kind == ToolKind.TRANSFER:
            return {"ok": True, "message": "Transferring you to a person now."}, None
        return {"ok": True, "hours": self.config.business.hours, "prices": dict(self.config.policy.prices)}, None

    # --- the five kinds ---------------------------------------------------------------------------------------------

    def _by_lookup(self, value: str) -> Customer | None:
        lookup = self.config.policy.lookup_field
        return next((c for c in self.config.database.customers if canon(c.identity[lookup]) == canon(value)), None)

    def _no_account(self) -> dict:
        return {"ok": False, "message": f"No account found for that {self.config.policy.lookup_field}."}

    def _verify(self, args: dict[str, str]) -> dict:
        fields = self.config.policy.id_check_fields
        for c in self.config.database.customers:
            if all(canon(args[f]) == canon(c.identity[f]) for f in fields):
                return {"ok": True, "verified": True, "name": c.name}
        return {"ok": False, "verified": False, "message": "No customer matches those details."}

    def _records_of(self, customer: Customer) -> list[dict]:
        """The customer's records. Records with no customer_id key (the airline schedule) belong to nobody."""
        return [r for r in self.config.database.records if r.get("customer_id") == customer.id]

    def _read(self, args: dict[str, str]) -> dict:
        c = self._by_lookup(args[self.config.policy.lookup_field])
        if c is None:
            return self._no_account()
        return {"ok": True, "name": c.name, **c.private, "records": [dict(r) for r in self._records_of(c)]}

    def _write(self, tool: Tool, args: dict[str, str]) -> dict:
        c = self._by_lookup(args[self.config.policy.lookup_field])
        if c is None:
            return self._no_account()
        mine = self._records_of(c)
        for param in tool.params:
            if param.endswith("_id") and not any(param in r and canon(r[param]) == canon(args[param]) for r in mine):
                return {"ok": False, "message": f"No {param.replace('_', ' ')} like that on this account."}
        if any(not _is_date(args[p]) for p, t in tool.params.items() if t == ParamType.DATE):
            return {"ok": False, "message": "Please give the date as YYYY-MM-DD."}
        if any(not _TIME.fullmatch(args[p]) for p, t in tool.params.items() if t == ParamType.TIME):
            return {"ok": False, "message": "Please give the time as HH:MM."}
        # What is booked must exist. A `service` must be on the price list. A `new_<key>` (new_flight) must be a <key> in the
        # records (the schedule), on the given date when the tool has one. A date outside what the shop or airline offers is
        # refused here; a date that merely has the wrong year is not (service bookings take any year: the agent's mistake to measure).
        if "service" in tool.params and canon(args["service"]) not in {canon(k) for k in self.config.policy.prices}:
            return {"ok": False, "message": "We don't offer that service."}
        for param in tool.params:
            key = param.removeprefix("new_")
            if key != param and any(key in r for r in self.config.database.records):
                on_date = "date" in tool.params
                if not any(key in r and canon(r[key]) == canon(args[param]) and (not on_date or ("date" in r and canon(r["date"]) == canon(args["date"])))
                           for r in self.config.database.records):
                    return {"ok": False, "message": f"No {key} {args[param]} on that date." if on_date else f"No {key} {args[param]}."}
        confirmation = f"{tool.name[:3].upper()}-{1001 + len(self.writes)}"
        self.writes.append({"tool": tool.name, "args": dict(args), "confirmation": confirmation})
        return {"ok": True, "confirmation": confirmation}
