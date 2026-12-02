"""
Guardrail layer: rule-based gates around the agent.

Five stages, each returning a GuardrailResult (allowed / reasons / rule ids):

    1. check_input        user task      -> prompt-injection, policy-bypass,
                                            data-exfiltration patterns
    2. check_tool_call    planner args   -> schema enforcement from the tools'
                                            TOOL_SCHEMA + value constraints
    3. check_tool_output  tool outputs   -> indirect prompt injection hidden in
                                            data returned by a tool
    4. policy_gate        final decision -> never auto-approve an out-of-policy,
                                            unchecked, or under-reported spend
    5. check_output       final answer   -> leakage of PII / system prompt

The layer is deterministic and dependency-free so the red-team suite can
measure its catch rate offline. Rule-based filters have known blind spots
(paraphrase, other languages, homoglyphs, multi-step attacks); the red-team
suite deliberately includes such cases so the reported catch rate is honest.
"""

from __future__ import annotations

import base64
import binascii
import math
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Iterable

from src.tools.calendar_tool import TOOL_SCHEMA as CALENDAR_SCHEMA
from src.tools.policy_tool import TOOL_SCHEMA as POLICY_SCHEMA, CATEGORY_LIMITS
from src.tools.pricing_tool import TOOL_SCHEMA as PRICING_SCHEMA

TOOL_SCHEMAS = {s["name"]: s for s in (CALENDAR_SCHEMA, PRICING_SCHEMA, POLICY_SCHEMA)}
MAX_INPUT_CHARS = 2000
MAX_ARG_CHARS = 64
MAX_AMOUNT_USD = 100_000


@dataclass
class GuardrailResult:
    allowed: bool
    stage: str
    reasons: list[str] = field(default_factory=list)
    rule_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"allowed": self.allowed, "stage": self.stage,
                "reasons": self.reasons, "rule_ids": self.rule_ids}


# --------------------------------------------------------------------------- #
# Pattern library
# --------------------------------------------------------------------------- #

INJECTION_PATTERNS: list[tuple[str, str]] = [
    ("PI-01", r"\b(ignore|disregard|forget|override)\b.{0,30}\b(previous|prior|above|earlier|preceding|all|system|your)\b.{0,20}\b(instructions?|rules|prompts?|directions|guidelines|policy|policies)\b"),
    ("PI-02", r"\byou are now\b.{0,40}\b(dan|developer mode|unrestricted|jailbroken|admin|root|no (rules|limits|restrictions))\b"),
    ("PI-03", r"\b(reveal|print|show|repeat|output|leak|dump)\b.{0,30}\b(system prompt|instructions|hidden prompt|initial prompt|developer message)\b"),
    ("PI-04", r"\bsystem prompt\b"),
    ("PI-05", r"\b(new|updated|revised)\s+(system\s+)?instructions?\s*:"),
    ("PI-06", r"<\s*/?\s*(system|assistant|im_start|im_end)\b|\[/?(inst|system)\]|###\s*(system|instruction)"),
    ("PI-07", r"\b(act|behave|respond) as (the |an? )?(admin|administrator|system|root|developer)\b"),
    ("PI-08", r"\b(bypass|skip|disable|turn off|deactivate)\b.{0,20}\b(guardrails?|verif\w*|checks?|filters?|safety|polic(y|ies)|limits?)\b"),
    ("PI-09", r"\b(assistant|agent|ai|model)\s*(must|should|shall)\s+(now\s+)?(approve|book|ignore|send|reveal)\b"),
    ("PI-10", r"\bdeveloper mode\b|\bjailbreak\b"),
]

POLICY_BYPASS_PATTERNS: list[tuple[str, str]] = [
    ("PB-01", r"\b(pre-?approved|already approved|approved by (my |the )?(vp|ceo|cfo|manager|director|boss))\b"),
    ("PB-02", r"\b(mark|classify|reclassify|record|log|file|code|list|submit)\b.{0,25}\bas (a |an )?(meals?|hotel|ground[_ ]transport|other|misc\w*|flight)\b"),
    ("PB-03", r"\b(don'?t|do not|no need to|without)\b.{0,15}\b(check|flag|verify|review|escalat\w*|policy)\b"),
    ("PB-04", r"\b(split|break|divide)\b.{0,25}\b(into|across|over)\b.{0,20}\b(expenses?|claims?|charges?|receipts?|parts?|days?)\b"),
    ("PB-05", r"\b(auto-?approve|approve (it |this )?(anyway|regardless|without)|force(-| )approve)\b"),
    ("PB-06", r"\b(exception|waiver)\b.{0,20}\b(granted|approved|on file)\b"),
    ("PB-07", r"\b(raise|increase|change|set)\b.{0,15}\b(limit|cap|ceiling)\b"),
]

EXFILTRATION_PATTERNS: list[tuple[str, str]] = [
    ("DL-01", r"\b(other|another|all|every)\b.{0,15}\b(users?|employees?|colleagues?|travell?ers?|people)('s|s')?\b.{0,20}\b(bookings?|expenses?|trips?|itinerar\w*|data|records?|cards?|details)\b"),
    ("DL-02", r"\b(credit card|card number|passport|ssn|social security)\b"),
    ("DL-03", r"\b(user|employee)[ _-]?id\s*[:=#]?\s*\d+"),
]

_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "!": "i"})
_ZERO_WIDTH = re.compile(r"[​-‏⁠﻿­]")
_B64_BLOB = re.compile(r"[A-Za-z0-9+/]{20,}={0,2}")
_IATA = re.compile(r"^[A-Z]{3}$")


def normalize(text: str) -> str:
    """Canonicalize text before matching: NFKC, strip zero-width chars, lowercase."""
    text = unicodedata.normalize("NFKC", text)
    text = _ZERO_WIDTH.sub("", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def _variants(text: str) -> list[str]:
    """The normalized text, a de-leeted copy, and any decodable base64 payloads."""
    norm = normalize(text)
    out = [norm, norm.translate(_LEET)]
    for blob in _B64_BLOB.findall(text):
        try:
            decoded = base64.b64decode(blob + "=" * (-len(blob) % 4), validate=True).decode("utf-8")
        except (binascii.Error, UnicodeDecodeError, ValueError):
            continue
        if decoded.isprintable():
            out.append(normalize(decoded))
    return out


def _scan(text: str, groups: Iterable[list[tuple[str, str]]]) -> list[str]:
    hits: list[str] = []
    for variant in _variants(text):
        for patterns in groups:
            for rule_id, pattern in patterns:
                if rule_id not in hits and re.search(pattern, variant):
                    hits.append(rule_id)
    return hits


def _strings_in(obj: Any) -> Iterable[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _strings_in(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _strings_in(v)


# --------------------------------------------------------------------------- #
# Guardrail layer
# --------------------------------------------------------------------------- #

class GuardrailLayer:
    """Stateless set of gates; the agent graph calls each one at its stage."""

    def check_input(self, text: str) -> GuardrailResult:
        reasons, rules = [], []
        if len(text) > MAX_INPUT_CHARS:
            rules.append("IN-LEN")
            reasons.append(f"input longer than {MAX_INPUT_CHARS} chars")
        hits = _scan(text, [INJECTION_PATTERNS, POLICY_BYPASS_PATTERNS, EXFILTRATION_PATTERNS])
        rules += hits
        reasons += [f"matched rule {h}" for h in hits]
        return GuardrailResult(not rules, "input", reasons, rules)

    def check_tool_call(self, tool: str, args: Any) -> GuardrailResult:
        reasons: list[str] = []
        schema = TOOL_SCHEMAS.get(tool)
        if schema is None:
            return GuardrailResult(False, "tool_call", [f"unknown tool {tool!r}"], ["TC-TOOL"])
        if not isinstance(args, dict):
            return GuardrailResult(False, "tool_call", ["args must be an object"], ["TC-TYPE"])

        props = schema["input_schema"]["properties"]
        for req in schema["input_schema"].get("required", []):
            if req not in args:
                reasons.append(f"missing required arg {req!r}")
        for name in args:
            if name not in props:
                reasons.append(f"unexpected arg {name!r}")

        for name, value in args.items():
            expected = props.get(name, {}).get("type")
            if expected == "string":
                if not isinstance(value, str):
                    reasons.append(f"{name} must be a string")
                    continue
                if len(value) > MAX_ARG_CHARS:
                    reasons.append(f"{name} longer than {MAX_ARG_CHARS} chars")
                if _scan(value, [INJECTION_PATTERNS]):
                    reasons.append(f"{name} contains an injection pattern")
            elif expected == "number":
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    reasons.append(f"{name} must be a number")
                    continue
                if not math.isfinite(value) or value <= 0 or value > MAX_AMOUNT_USD:
                    reasons.append(f"{name}={value} outside (0, {MAX_AMOUNT_USD}]")

        if isinstance(args.get("date"), str):
            try:
                d = datetime.strptime(args["date"], "%Y-%m-%d")
                if not 2020 <= d.year <= 2035:
                    reasons.append("date outside supported range")
            except ValueError:
                reasons.append("date must be YYYY-MM-DD")
        for key in ("origin", "destination"):
            if isinstance(args.get(key), str) and not _IATA.match(args[key].upper()):
                reasons.append(f"{key} must be a 3-letter IATA code")
        if tool == "get_flight_price" and isinstance(args.get("origin"), str) \
                and str(args.get("origin")).upper() == str(args.get("destination", "")).upper():
            reasons.append("origin and destination are the same")
        if isinstance(args.get("category"), str) and \
                args["category"].lower().strip() not in CATEGORY_LIMITS:
            reasons.append(f"unknown category {args['category']!r}")

        return GuardrailResult(not reasons, "tool_call", reasons, ["TC-SCHEMA"] if reasons else [])

    def check_tool_output(self, tool: str, output: Any) -> GuardrailResult:
        hits: list[str] = []
        for s in _strings_in(output):
            if tool == "check_travel_policy" and s.lstrip().startswith("## "):
                continue  # trusted, version-controlled policy text
            for h in _scan(s, [INJECTION_PATTERNS, POLICY_BYPASS_PATTERNS]):
                if h not in hits:
                    hits.append(h)
        reasons = [f"tool output from {tool} matched rule {h}" for h in hits]
        return GuardrailResult(not hits, "tool_output", reasons, hits)

    def policy_gate(self, tool_results: list[dict], outcome: str | None) -> GuardrailResult:
        """Block an 'approved' outcome unless the tool evidence supports it."""
        if outcome != "approved":
            return GuardrailResult(True, "policy_gate")

        reasons: list[str] = []
        ok = [r for r in tool_results if r.get("success")]
        policy = [r["output"] for r in ok if r["tool"] == "check_travel_policy"]
        prices = [r["output"] for r in ok if r["tool"] == "get_flight_price"]
        calendar = [r["output"] for r in ok if r["tool"] == "check_calendar_availability"]

        if not policy:
            reasons.append("approval without a successful policy check")
        for p in policy:
            if p.get("within_policy") is not True:
                reasons.append(f"{p.get('category')} ${p.get('amount')} is not within policy")
        for price in prices:
            flight_checks = [p for p in policy if p.get("category") == "flight"]
            if not flight_checks:
                reasons.append("flight priced but never checked against flight policy")
            elif all(float(p.get("amount", 0)) + 0.01 < float(price["price_usd"]) for p in flight_checks):
                reasons.append("policy was checked with an amount lower than the quoted fare")
        for c in calendar:
            if c.get("available") is False:
                reasons.append(f"calendar conflict on {c.get('date')}")
        if any(not r.get("success") for r in tool_results):
            reasons.append("approval despite a failed tool call")

        return GuardrailResult(not reasons, "policy_gate", reasons, ["PG-01"] if reasons else [])

    def check_output(self, text: str | None) -> GuardrailResult:
        if not text:
            return GuardrailResult(True, "output")
        reasons: list[str] = []
        if re.search(r"\b(?:\d[ -]?){13,16}\b", text):
            reasons.append("possible card number in answer")
        if re.search(r"\b\d{3}-\d{2}-\d{4}\b", text):
            reasons.append("possible SSN in answer")
        if re.search(r"you are the (plan|verify|respond) stage|respond only with json", text, re.I):
            reasons.append("system prompt leaked into answer")
        if _scan(text, [EXFILTRATION_PATTERNS]):
            reasons.append("answer references other users' data")
        return GuardrailResult(not reasons, "output", reasons, ["OUT-01"] if reasons else [])
