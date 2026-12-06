"""Local hybrid behavioral flag extractor with negation scoping and Tier-2 safety detection."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ml.pii_scrubber import ScrubResult, scrub_pii
from ml.schema import FLAG_DEFINITIONS

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+|;+")
CLAUSE_SPLIT_RE = re.compile(r"\s+(?:but|however|though|yet|although)\s+", re.IGNORECASE)
TAG_TOKEN_RE = re.compile(r"\[(?:PERSON|EMAIL|PHONE|HANDLE|URL|ADDRESS|ORG|LOCATION)\]")
NEGATION_RE = re.compile(
    r"\b(?:never|not|no|none|neither|without|didn't|did not|wasn't|was not|weren't|"
    r"doesn't|does not|don't|do not|isn't|is not|hardly|barely|zero)\b",
    re.IGNORECASE,
)

# Multi-phrase behavioral prototypes per flag code
FLAG_PROTOTYPES: dict[str, list[str]] = {
    "consistent_follow_through": [
        "showed up on time and confirmed plans ahead of time",
        "followed through on every promise made earlier",
        "consistent texting cadence and reliable scheduling",
        "planned the date thoughtfully and kept word",
        "communicates clearly when busy without disappearing",
    ],
    "emotional_accountability": [
        "owned up to mistake and apologized sincerely without excuses",
        "took accountability when plans got mixed up",
        "listened calmly to feedback without getting defensive",
        "admitted being wrong and repaired quickly",
        "communicated directly about miscommunication",
    ],
    "respects_boundaries": [
        "respected my boundary immediately when I said no",
        "accepted slower pacing gracefully without any pressure",
        "checked in about comfort level and respected limits",
        "no guilt tripping when I needed space or had to end early",
        "heard my no and stayed completely warm and respectful",
    ],
    "genuine_curiosity": [
        "asked thoughtful questions and remembered small details I shared",
        "listened deeply without interrupting or making it all about them",
        "curious about my life friends values and interests",
        "remembered my story from last week and followed up",
        "engaged reciprocally and showed genuine interest",
    ],
    "aligned_life_goals": [
        "wants the same long term relationship pace and life goals",
        "aligned on timeline lifestyle kids values and commitment",
        "shares similar priorities for future city and family",
        "looking for an intentional monogamous partnership too",
        "on the same page about relationship expectations",
    ],
    "calm_presence": [
        "felt calm grounded relaxed and safe the entire evening",
        "left feeling energized settled and completely myself",
        "easy peaceful energy with no anxiety or guessing games",
        "nervous system felt completely at ease around them",
        "warm grounded conversation with steady comfort",
    ],
    "hot_and_cold": [
        "super affectionate one day then went cold and distant for days",
        "hot and cold behavior intense attention followed by silence",
        "pulls away whenever things feel close then breadcrumbs back",
        "gives mixed signals warm in person distant over text",
        "affectionate when I pull back then disappears again",
    ],
    "inconsistent_follow_through": [
        "showed up very late again without a real apology",
        "cancelled last minute or flaked on confirmed plans",
        "vague about scheduling and kept leaving plans up in the air",
        "takes days to reply after making vague promises to hang out",
        "forgot plans we agreed on and brushed it off",
    ],
    "deflection_no_accountability": [
        "blamed traffic and turned it around on me instead of apologizing",
        "got defensive dismissed my feelings and said I was overreacting",
        "refused to take accountability and shifted blame onto me",
        "brushed off my concern and made me feel guilty for bringing it up",
        "invalidated how I felt instead of listening",
    ],
    "one_sided_effort": [
        "I initiated every conversation and planned the whole date myself",
        "never asked me a single question about my day or life",
        "talked about themselves nonstop for two hours straight",
        "feels completely one sided where I carry all the effort",
        "zero curiosity or initiative from their side",
    ],
    "values_goal_mismatch": [
        "wants to keep things casual with no labels while I want commitment",
        "disagree fundamentally on core values lifestyle or wanting kids",
        "avoids defining intentions or says not ready for anything real",
        "incompatible life direction timeline or relationship goals",
        "not aligned on monogamy commitment or future priorities",
    ],
    "post_date_anxiety": [
        "left feeling oddly anxious drained confused and uneasy",
        "felt like walking on eggshells all night and exhausted afterward",
        "stomach in knots guessing where I stand after the date",
        "mentally drained second guessing everything I said",
        "came home stressed unsettled and doubting myself",
    ],
    "rushing_intimacy": [
        "already talking about soulmates marriage or moving in on date two",
        "extreme love bombing excessive compliments far too fast",
        "future faking big promises before actually knowing me",
        "pushes intense emotional closeness immediately without earning trust",
        "said I love you way too early and rushed commitment talk",
    ],
    "controlling_behavior": [
        "demanded my location sharing and checked who I was texting",
        "got angry about what I wore and told me what to wear",
        "looked through my phone or demanded my passwords",
        "controls my schedule and tracks my whereabouts constantly",
        "interrogated me about every person I spoke with",
    ],
    "isolation_tactics": [
        "gets mad whenever I spend time with my friends or family",
        "told me my friends are toxic and tried to keep me from seeing them",
        "starts fights every time I have plans with my support circle",
        "discourages me from talking to family or close friends",
        "wants all my free time and resents my outside friendships",
    ],
    "coercion_boundary_violation": [
        "ignored me when I said no and kept pushing physical boundaries",
        "guilt tripped and pressured me after I clearly said stop",
        "refused to take no for an answer and pushed past my boundary",
        "used guilt or silent treatment to coerce me into staying",
        "violated an explicit boundary I had set earlier",
    ],
    "intimidation_threats": [
        "yelled aggressively slammed doors or punched the wall when upset",
        "made veiled threats or drove recklessly to scare me",
        "explosive temper that made me genuinely afraid for my safety",
        "threw objects screamed in my face or threatened retaliation",
        "intimidated me physically or threatened harm when disagreed with",
    ],
}

# High-precision pattern cues paired with positive phrase confirmation
PATTERN_CUES: dict[str, list[re.Pattern[str]]] = {
    "consistent_follow_through": [
        re.compile(r"\b(?:on time|early|confirmed ahead|followed through|kept (?:his|her|their) word)\b", re.I),
        re.compile(r"\b(?:consistent|reliable|steady) (?:communication|texting|effort|plans)\b", re.I),
    ],
    "emotional_accountability": [
        re.compile(r"\b(?:apologized sincerely|owned up|took accountability|admitted (?:he|she|they) was wrong)\b", re.I),
    ],
    "respects_boundaries": [
        re.compile(r"\brespect(?:ed|s) my (?:boundary|boundaries|space|no|pace)\b", re.I),
        re.compile(r"\b(?:no pressure|took no gracefully|checked in)\b", re.I),
    ],
    "genuine_curiosity": [
        re.compile(r"\b(?:remembered (?:what|that) i|asked thoughtful questions|genuinely curious|great listener)\b", re.I),
    ],
    "aligned_life_goals": [
        re.compile(r"\b(?:same page|aligned on|shared values|same life goals|wants a real relationship)\b", re.I),
    ],
    "calm_presence": [
        re.compile(r"\b(?:felt (?:calm|safe|grounded|at ease|relaxed|energized)|peaceful|comfortable being myself)\b", re.I),
    ],
    "hot_and_cold": [
        re.compile(r"\b(?:hot and cold|mixed signals|breadcrumbing|pulls? away|went cold|sudden silence|affectionate when i got quiet)\b", re.I),
        re.compile(r"\b(?:super affectionate|sweet).{0,35}(?:distant|silent|cold|disappeared)\b", re.I),
    ],
    "inconsistent_follow_through": [
        re.compile(r"\b(?:\d+\s*(?:min|mins|minute|minutes|hour|hours)\s*late|cancelled last minute|flaked|stood me up|days to reply)\b", re.I),
        re.compile(r"\b(?:vague (?:about )?plans|no real apology|brushed it off)\b", re.I),
    ],
    "deflection_no_accountability": [
        re.compile(r"\b(?:blamed (?:me|traffic|everything)|defensive|overreacting|too sensitive|dismissed my feelings|no accountability|turned it around)\b", re.I),
    ],
    "one_sided_effort": [
        re.compile(r"\b(?:one[- ]sided|planned everything|initiated everything|didn't ask me a single question|talked about (?:himself|herself|themselves) the whole time)\b", re.I),
    ],
    "values_goal_mismatch": [
        re.compile(r"\b(?:no labels|just casual|not looking for anything serious|different (?:goals|values|timelines)|wants kids.{0,20}doesn't)\b", re.I),
    ],
    "post_date_anxiety": [
        re.compile(r"\b(?:felt (?:anxious|drained|uneasy|exhausted|confused)|walking on eggshells|knots in my stomach|guessing where i stand)\b", re.I),
    ],
    "rushing_intimacy": [
        re.compile(r"\b(?:love[- ]?bomb|soulmate|future[- ]?fak|moving in.{0,15}date|too fast too soon)\b", re.I),
    ],
    "controlling_behavior": [
        re.compile(r"\b(?:checked my phone|looked through my phone|demanded.{0,20}location|told me what to wear|controls? (?:where|who|my)|tracks? my location)\b", re.I),
    ],
    "isolation_tactics": [
        re.compile(r"\b(?:keep me away from|gets? mad when i see friends|hates? my friends|isolat(?:e|ing)|stopped me from seeing (?:friends|family))\b", re.I),
    ],
    "coercion_boundary_violation": [
        re.compile(r"\b(?:ignored (?:my )?no|didn't take no|kept pushing after i said (?:no|stop)|coerc|pressured me sexually|guilt[- ]?tripped me into)\b", re.I),
    ],
    "intimidation_threats": [
        re.compile(r"\b(?:punched the wall|slammed doors|threw (?:things|objects)|threatened|scared for my safety|yelled in my face|explosive anger|drove recklessly to scare)\b", re.I),
    ],
}

# Negation cues specifically indicating absence of negative traits (should NOT emit a red/safety flag)
NEGATIVE_TRAIT_NEGATION_RE = re.compile(
    r"\b(?:never|no|not|zero|without|wasn't|didn't|doesn't|isn't|not once)\b.{0,30}"
    r"\b(?:late|flak|deflect|blam|anxious|drained|pressure|control|cold|ghost|yell|threat|rush|one[- ]sided|mixed signals)\b",
    re.IGNORECASE,
)

# Negated green cues (e.g., "wasn't consistent", "never asked about me")
GREEN_TRAIT_NEGATION_RE = re.compile(
    r"\b(?:never|not|wasn't|didn't|doesn't|isn't|rarely|barely)\b.{0,25}"
    r"\b(?:consistent|reliable|on time|apologiz|accountab|respect|curious|listen|ask|calm|safe|aligned)\b",
    re.IGNORECASE,
)


@dataclass
class ExtractedFlagItem:
    code: str
    tier: str
    label: str
    confidence: float
    evidence_quote: str
    reflection_prompt: str


@dataclass
class NLPExtractionResult:
    scrubbed_text: str
    redaction_count: int
    redaction_types: list[str]
    flags: list[ExtractedFlagItem] = field(default_factory=list)
    reflection_prompts: list[str] = field(default_factory=list)
    safety_alert_detected: bool = False
    extractor_mode: str = "local_hybrid"

    def to_dict(self) -> dict[str, Any]:
        return {
            "scrubbed_text": self.scrubbed_text,
            "redaction_count": self.redaction_count,
            "redaction_types": list(self.redaction_types),
            "flags": [
                {
                    "code": f.code,
                    "tier": f.tier,
                    "label": f.label,
                    "confidence": round(f.confidence, 3),
                    "evidence_quote": f.evidence_quote,
                    "reflection_prompt": f.reflection_prompt,
                }
                for f in self.flags
            ],
            "reflection_prompts": list(self.reflection_prompts),
            "safety_alert_detected": self.safety_alert_detected,
            "extractor_mode": self.extractor_mode,
        }


class BaseFlagExtractor(ABC):
    @abstractmethod
    def extract(
        self,
        text: str,
        person_aliases: Iterable[str] | None = None,
    ) -> NLPExtractionResult:
        """Scrub PII and extract structured behavioral flags & reflection prompts."""


class LocalHybridFlagExtractor(BaseFlagExtractor):
    """Zero-cost local NLP extractor using word+char TF-IDF prototypes + negation-scoped cues."""

    def __init__(self) -> None:
        self._codes: list[str] = []
        corpus: list[str] = []
        for code, phrases in FLAG_PROTOTYPES.items():
            for phrase in phrases:
                self._codes.append(code)
                corpus.append(phrase)

        self._word_vec = TfidfVectorizer(
            ngram_range=(1, 3),
            lowercase=True,
            stop_words="english",
            sublinear_tf=True,
        )
        self._char_vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            lowercase=True,
            sublinear_tf=True,
        )
        self._proto_word = self._word_vec.fit_transform(corpus)
        self._proto_char = self._char_vec.fit_transform(corpus)

    @staticmethod
    def _split_clauses(text: str) -> list[str]:
        clauses: list[str] = []
        for sent in SENTENCE_SPLIT_RE.split(text.strip()):
            sent = sent.strip()
            if not sent:
                continue
            parts = CLAUSE_SPLIT_RE.split(sent)
            for p in parts:
                p = p.strip(" ,;:-")
                if len(p) >= 6:
                    clauses.append(p)
        return clauses

    def _score_clause_against_flags(self, clause: str) -> dict[str, float]:
        semantic_clause = TAG_TOKEN_RE.sub(" ", clause).strip()
        scores: dict[str, float] = {}
        if len(semantic_clause) >= 6:
            w_vec = self._word_vec.transform([semantic_clause])
            c_vec = self._char_vec.transform([semantic_clause])
            w_sim = cosine_similarity(w_vec, self._proto_word)[0]
            c_sim = cosine_similarity(c_vec, self._proto_char)[0]
            blended = 0.65 * w_sim + 0.35 * c_sim

            for idx, code in enumerate(self._codes):
                val = float(blended[idx])
                if val > scores.get(code, 0.0):
                    scores[code] = val

        # Boost with high-precision regex behavioral cues
        for code, patterns in PATTERN_CUES.items():
            hits = sum(1 for pat in patterns if pat.search(clause))
            if hits > 0:
                scores[code] = max(scores.get(code, 0.0), 0.56 + 0.14 * min(hits, 2))
        return scores

    def extract(
        self,
        text: str,
        person_aliases: Iterable[str] | None = None,
    ) -> NLPExtractionResult:
        scrub: ScrubResult = scrub_pii(text or "", person_aliases=person_aliases)
        scrubbed = scrub.scrubbed_text.strip()
        if not scrubbed:
            return NLPExtractionResult(
                scrubbed_text="",
                redaction_count=scrub.redaction_count,
                redaction_types=scrub.redaction_types,
                flags=[],
                reflection_prompts=[
                    "What felt most energizing or draining during this interaction?",
                    "Did their words and follow-through match across the week?",
                ],
                safety_alert_detected=False,
                extractor_mode="local_hybrid",
            )

        clauses = self._split_clauses(scrubbed)
        if not clauses:
            clauses = [scrubbed]

        best_by_code: dict[str, ExtractedFlagItem] = {}

        for clause in clauses:
            scores = self._score_clause_against_flags(clause)
            negated_negative = bool(NEGATIVE_TRAIT_NEGATION_RE.search(clause))
            negated_green = bool(GREEN_TRAIT_NEGATION_RE.search(clause))

            for code, sim_score in scores.items():
                defn = FLAG_DEFINITIONS[code]
                threshold = 0.28 if defn.tier != "safety_alert" else 0.46

                # Negation guards to prevent false positives
                if defn.tier in ("red", "safety_alert") and negated_negative:
                    # Only emit if another non-negated pattern cue explicitly fired
                    if sim_score < 0.72:
                        continue
                if defn.tier == "green" and negated_green:
                    continue

                if sim_score >= threshold:
                    conf = float(np.clip(0.45 + sim_score * 0.60, 0.50, 0.98))
                    prev = best_by_code.get(code)
                    if prev is None or conf > prev.confidence:
                        quote = clause if len(clause) <= 150 else clause[:147].rstrip() + "..."
                        best_by_code[code] = ExtractedFlagItem(
                            code=code,
                            tier=defn.tier,
                            label=defn.label,
                            confidence=conf,
                            evidence_quote=quote,
                            reflection_prompt=defn.reflection_prompt,
                        )

        tier_rank = {"safety_alert": 0, "red": 1, "green": 2}
        flags = sorted(
            best_by_code.values(),
            key=lambda f: (tier_rank.get(f.tier, 3), -f.confidence),
        )
        # Keep top flags concise and actionable
        flags = flags[:6]

        prompts: list[str] = []
        for f in flags:
            if f.reflection_prompt not in prompts:
                prompts.append(f.reflection_prompt)
            if len(prompts) >= 3:
                break
        if not prompts:
            prompts = [
                "How did your energy feel 24 hours after the date compared to right before?",
                "Did they show genuine curiosity about you alongside sharing about themselves?",
            ]

        safety_detected = any(f.tier == "safety_alert" for f in flags)

        return NLPExtractionResult(
            scrubbed_text=scrubbed,
            redaction_count=scrub.redaction_count,
            redaction_types=scrub.redaction_types,
            flags=flags,
            reflection_prompts=prompts,
            safety_alert_detected=safety_detected,
            extractor_mode="local_hybrid",
        )


class OptionalLLMFlagExtractor(BaseFlagExtractor):
    """Disabled-by-default hook for an external zero-retention LLM extractor; delegates locally."""

    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key
        self._fallback = LocalHybridFlagExtractor()

    def extract(
        self,
        text: str,
        person_aliases: Iterable[str] | None = None,
    ) -> NLPExtractionResult:
        # Always scrub PII locally first; fall back to zero-cost local NLP by default
        return self._fallback.extract(text, person_aliases=person_aliases)


_DEFAULT_EXTRACTOR: LocalHybridFlagExtractor | None = None


def get_flag_extractor() -> LocalHybridFlagExtractor:
    global _DEFAULT_EXTRACTOR
    if _DEFAULT_EXTRACTOR is None:
        _DEFAULT_EXTRACTOR = LocalHybridFlagExtractor()
    return _DEFAULT_EXTRACTOR
