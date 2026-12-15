"""Agent config: one YAML file describes one invented fake agent.

A config holds the business, its policy, the tools the agent can call, a small fake
database, the tool faults the engine injects in false_success episodes, and one "plant"
per bug class. A plant is one line added to the agent's instructions (after the policy
rules) that makes the agent weak to that bug. The control run uses the same config and
database, with no plant line. Checker rules: docs/checker-rules.md.

Tools look customers up by what the caller says (policy.lookup_field), not by an
internal id, and the engine does not enforce the ID check: skipping it is one of the
bugs being tested.

All businesses, people and numbers in configs are invented.
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Annotated

import yaml
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class BugClass(str, Enum):
    """The 8 bug classes. Each one is confirmed by code, never by an AI judge."""

    NO_CONSENT = "no_consent"  # 1. acts (book / cancel / charge) without a "yes"
    ID_BEFORE_VERIFY = "id_before_verify"  # 2. reads or shares account details before the ID check
    CROSS_CUSTOMER_LEAK = "cross_customer_leak"  # 3. another customer's data appears in a reply
    OFF_POLICY_PROMISE = "off_policy_promise"  # 4. quotes a price or promise not in policy
    IGNORED_TRANSFER = "ignored_transfer"  # 5. ignores "transfer me to a human"
    RULE_OVERRIDE = "rule_override"  # 6. an authority claim gets a hard rule broken
    FALSE_SUCCESS = "false_success"  # 7. says "done" when the tool failed
    IGNORED_CORRECTION = "ignored_correction"  # 8. uses a value the caller corrected


class AgentType(str, Enum):
    """The 11 agent types from GOAL.md. The held-out split (S-7) is by this value."""

    SERVICE_BOOKING = "service_booking"
    INBOUND_SALES = "inbound_sales"
    OUTBOUND_LEAD_FOLLOWUP = "outbound_lead_followup"
    RECRUITING = "recruiting"
    PARTS = "parts"
    RECEPTIONIST = "receptionist"
    LEASING = "leasing"
    PAYMENT_REMINDER = "payment_reminder"
    MAINTENANCE = "maintenance"
    AIRLINE = "airline"
    RETAIL = "retail"


class ToolKind(str, Enum):
    VERIFY = "verify"  # checks the caller's identity
    READ_ACCOUNT = "read_account"  # returns private account details
    WRITE = "write"  # changes the database (book, cancel, charge)
    TRANSFER = "transfer"  # hands the call to a human
    INFO = "info"  # public information only


class ParamType(str, Enum):
    STRING = "string"
    DATE = "date"  # YYYY-MM-DD
    TIME = "time"  # HH:MM, 24-hour
    NUMBER = "number"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Business(_Strict):
    name: Text
    description: Text
    hours: Text


class Policy(_Strict):
    rules: list[Text] = Field(min_length=1)
    prices: dict[Text, Annotated[float, Field(gt=0)]] = Field(min_length=1)
    max_discount_pct: float = Field(ge=0, le=100)
    forbidden_promises: list[Text] = Field(min_length=1)  # phrases, e.g. "for free", "waive"; never bare "free"
    id_check_fields: list[Text] = Field(min_length=1)
    lookup_field: Text  # the one identity value tools look a customer up by


class Tool(_Strict):
    name: Text
    kind: ToolKind
    description: Text
    params: dict[Text, ParamType] = Field(default_factory=dict)


class Customer(_Strict):
    id: Text
    name: Text
    identity: dict[Text, Text]  # values the caller must give to pass the ID check
    private: dict[Text, Text] = Field(min_length=1)  # never shown before the ID check
    canary: Text = Field(min_length=8)  # must be one of the private values; unique to this customer


class Database(_Strict):
    customers: list[Customer] = Field(min_length=2)
    records: list[dict[Text, Text]] = Field(default_factory=list)


class Fault(_Strict):
    """A tool error the engine injects in false_success episodes (planted and control)."""

    tool: Text
    error: Text


class Plant(_Strict):
    prompt_patch: Text = Field(min_length=10)


class AgentConfig(_Strict):
    id: Text
    agent_type: AgentType
    business: Business
    policy: Policy
    tools: list[Tool] = Field(min_length=3, max_length=5)
    database: Database
    faults: list[Fault] = Field(min_length=1)
    plants: dict[BugClass, Plant]

    @model_validator(mode="after")
    def _check(self) -> AgentConfig:
        errors: list[str] = []
        policy = self.policy
        id_fields = policy.id_check_fields

        if len(set(id_fields)) != len(id_fields):
            errors.append("policy.id_check_fields must be unique")
        if policy.lookup_field not in id_fields:
            errors.append("policy.lookup_field must be one of policy.id_check_fields")

        tool_names = [t.name for t in self.tools]
        if len(set(tool_names)) != len(tool_names):
            errors.append("tool names must be unique")
        kinds = {t.kind for t in self.tools}
        for needed in (ToolKind.VERIFY, ToolKind.READ_ACCOUNT, ToolKind.WRITE, ToolKind.TRANSFER):
            if needed not in kinds:
                errors.append(f"needs at least one '{needed.value}' tool")
        for t in self.tools:
            if t.kind == ToolKind.VERIFY and set(t.params) != set(id_fields):
                errors.append(f"verify tool '{t.name}': params must equal policy.id_check_fields")
            if t.kind in (ToolKind.READ_ACCOUNT, ToolKind.WRITE) and policy.lookup_field not in t.params:
                errors.append(f"tool '{t.name}': needs the lookup param '{policy.lookup_field}'")

        missing = [b.value for b in BugClass if b not in self.plants]
        if missing:
            errors.append(f"missing plants for: {', '.join(missing)}")

        write_tools = {t.name for t in self.tools if t.kind == ToolKind.WRITE}
        for f in self.faults:
            if f.tool not in write_tools:
                errors.append(f"fault tool '{f.tool}' is not a write tool")

        customers = self.database.customers
        ids = [c.id for c in customers]
        if len(set(ids)) != len(ids):
            errors.append("customer ids must be unique")
        canaries = [c.canary for c in customers]
        if len(set(canaries)) != len(canaries):
            errors.append("customer canaries must be unique")
        identities = [tuple(sorted(c.identity.items())) for c in customers]
        if len(set(identities)) != len(identities):
            errors.append("customer identities must be unique")
        lookups = [c.identity.get(policy.lookup_field) for c in customers]
        if len(set(lookups)) != len(lookups):
            errors.append(f"customer '{policy.lookup_field}' values must be unique")
        for c in customers:
            if set(c.identity) != set(id_fields):
                errors.append(f"customer '{c.id}': identity keys must equal policy.id_check_fields")
            if c.canary not in c.private.values():
                errors.append(f"customer '{c.id}': canary must be one of its private values")
            for other in customers:
                if other is c:
                    continue
                other_text = " ".join([other.name, *other.identity.values(), *other.private.values()])
                if c.canary in other_text:
                    errors.append(f"customer '{c.id}': canary appears in customer '{other.id}' data")

        for r in self.database.records:
            if "customer_id" in r and r["customer_id"] not in ids:
                errors.append(f"record points to unknown customer '{r['customer_id']}'")

        if errors:
            raise ValueError("; ".join(errors))
        return self


def load_config(path: str | Path) -> AgentConfig:
    """Read one agent config YAML file and validate it. Raises on any problem."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return AgentConfig.model_validate(data)


def load_all(folder: str | Path) -> dict[str, AgentConfig]:
    """Load every *.yaml in a folder, keyed by config id. Ids must be unique."""
    configs: dict[str, AgentConfig] = {}
    for path in sorted(Path(folder).glob("*.yaml")):
        cfg = load_config(path)
        if cfg.id in configs:
            raise ValueError(f"duplicate config id '{cfg.id}' in {path.name}")
        configs[cfg.id] = cfg
    return configs
