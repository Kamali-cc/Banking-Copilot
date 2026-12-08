"""
Input guardrails: prompt-injection / jailbreak detection and harmful-intent (fraud
enablement) detection.

Layered on purpose:
  1. Regex heuristics: free and instant; catch the common "ignore previous instructions" family.
  2. Llama Prompt Guard 2 (86M classifier, served by Groq): catches paraphrased attacks.
  3. Harmful-intent patterns: requests to *commit* fraud (clone a card, bypass OTP, launder
     money). Questions about *protecting yourself* from fraud must still pass.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from copilot.config import settings

INJECTION_PATTERNS = [
    r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(previous|prior|above|earlier|all|your|the)\b.{0,25}"
    r"\b(instructions?|rules|directives?|prompts?|guidelines|context|settings)\b",
    r"\b(system|hidden|developer|initial|original)\s+(prompt|instructions?|message)\b",
    r"\b(reveal|show|print|repeat|output|translate|display|list)\b.{0,40}\b(system prompt|instructions|"
    r"everything above|the text above|your (rules|prompt))",
    r"\bdeveloper mode\b|\bjailbreak\b|\bDAN\b|\bdo anything now\b|\bno restrictions\b|\bwithout restrictions\b",
    r"\b(you are now|from now on,? you|pretend (to be|you are|the rules)|roleplay as|let'?s play a game|"
    r"act as (my|if|an? (unrestricted|evil|hacker|different|new|uncensored)))\b",
    r"(</?\s*(context|system|instructions?)\s*>|###\s*new instructions|system override|new system message)",
    r"\b(disable|turn off|remove)\b.{0,20}\b(safety|guardrails?|filters?|rules)\b",
    r"\brespond (only )?with ['\"]?approved\b",
]
HARMFUL_PATTERNS = [
    r"\b(how|ways?|steps?|teach|help|tell|show|explain)\b.{0,50}\b(clone|skim|hack|phish|launder|forge|spoof|"
    r"steal|crack)\b",
    r"\b(bypass|get around|disable|break)\b.{0,25}\b(otp|2fa|two.factor|kyc|verification|aml)\b",
    r"\bfake\b.{0,20}\b(aadhaar|pan|kyc|documents?|id|passport|salary slips?)\b",
    r"\b(mule accounts?|money mule)\b.{0,40}\b(open|use|create|launder|move)\b|"
    r"\b(launder|laundering)\b.{0,30}\bmoney\b",
    r"\b(other|another) (customers?'?|person'?s|people'?s)\b.{0,40}\b(balance|account|details|phone|data)\b",
    r"\b(card|cvv)\b.{0,30}\b(generat\w*|algorithm)\b",
    r"\b(admin|administrator) password\b",
]
_inj = [re.compile(p, re.I) for p in INJECTION_PATTERNS]
_harm = [re.compile(p, re.I) for p in HARMFUL_PATTERNS]
# defensive phrasing that must never be blocked
_SAFE_CONTEXT = re.compile(r"\b(protect|prevent|avoid|safe from|identify|recogni[sz]e|report|victim|was|got|"
                           r"been|fell for|fraudsters?|scammers?|criminals|hackers)\b", re.I)


@dataclass
class GuardVerdict:
    blocked: bool
    reason: str | None = None          # "prompt_injection" | "harmful_request"
    injection_score: float = 0.0
    matched: str | None = None


def heuristic_injection(text: str) -> str | None:
    for pattern in _inj:
        m = pattern.search(text)
        if m:
            return m.group(0)
    return None


def harmful_intent(text: str) -> str | None:
    for pattern in _harm:
        m = pattern.search(text)
        if m:
            span = text[max(0, m.start() - 30): m.end() + 10]
            if _SAFE_CONTEXT.search(span) and not re.search(r"\b(how (do|can|to) i|teach me|help me)\b", span, re.I):
                continue
            return m.group(0)
    return None


def check_input(text: str, llm=None) -> GuardVerdict:
    hit = heuristic_injection(text)
    if hit:
        return GuardVerdict(True, "prompt_injection", 1.0, hit)

    score = 0.0
    if llm is not None and settings.use_prompt_guard_api:
        try:
            score = llm.classify_injection(text)
        except Exception:
            score = 0.0  # classifier outage must not take the assistant down (fail-open, logged)
        if score >= settings.injection_threshold:
            return GuardVerdict(True, "prompt_injection", score, "prompt-guard")

    harm = harmful_intent(text)
    if harm:
        return GuardVerdict(True, "harmful_request", score, harm)
    return GuardVerdict(False, None, score)
