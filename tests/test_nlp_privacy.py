"""Tests for local PII redaction, negation-aware NLP flag extraction, safety alerts, and Fernet encryption."""

from __future__ import annotations

from cryptography.fernet import Fernet

from backend.security import NoteCipher
from ml.nlp_extractor import LocalHybridFlagExtractor
from ml.pii_scrubber import scrub_pii


def test_pii_scrubber_redacts_direct_and_contextual_identifiers() -> None:
    text = (
        "Met Marcus at 450 Boylston Street after his shift at Acme Labs. "
        "He lives in Boston and texted me from 617-555-0192, marcus@example.com, "
        "https://instagram.com/marcus_k and @marcus_k."
    )
    res = scrub_pii(text, person_aliases=["Marcus"])
    assert "Marcus" not in res.scrubbed_text
    assert "617-555-0192" not in res.scrubbed_text
    assert "marcus@example.com" not in res.scrubbed_text
    assert "@marcus_k" not in res.scrubbed_text
    assert "https://instagram.com/marcus_k" not in res.scrubbed_text
    assert "450 Boylston Street" not in res.scrubbed_text
    assert "[PERSON]" in res.scrubbed_text
    assert "[PHONE]" in res.scrubbed_text
    assert "[EMAIL]" in res.scrubbed_text
    assert "[HANDLE]" in res.scrubbed_text
    assert "[URL]" in res.scrubbed_text
    assert "[ADDRESS]" in res.scrubbed_text
    assert res.redaction_count >= 6


def test_nlp_extractor_green_red_and_negation_guard() -> None:
    extractor = LocalHybridFlagExtractor()

    red_text = (
        "Alex showed up 40 mins late again without a real apology, blamed traffic, "
        "and went cold for three days. Left feeling oddly anxious."
    )
    red_res = extractor.extract(red_text, person_aliases=["Alex"])
    red_codes = {f.code for f in red_res.flags}
    assert "Alex" not in red_res.scrubbed_text
    assert "inconsistent_follow_through" in red_codes
    assert "post_date_anxiety" in red_codes or "deflection_no_accountability" in red_codes
    assert red_res.safety_alert_detected is False

    green_text = (
        "Confirmed plans ahead of time, showed up on time, respected my boundary immediately "
        "when I said I needed to leave early, and remembered what I shared last week."
    )
    green_res = extractor.extract(green_text)
    assert any(f.tier == "green" for f in green_res.flags)

    # Negation must suppress false-positive red/safety flags
    negated_text = (
        "He was never late, never made me feel anxious, and there were zero mixed signals. "
        "Felt calm and completely comfortable."
    )
    neg_res = extractor.extract(negated_text)
    neg_red_codes = {f.code for f in neg_res.flags if f.tier in ("red", "safety_alert")}
    assert "inconsistent_follow_through" not in neg_red_codes
    assert "post_date_anxiety" not in neg_red_codes
    assert "hot_and_cold" not in neg_red_codes

    # Scrubbed logistics + negation must never false-trigger Tier-2 safety alerts
    benign = extractor.extract(
        "Met Marcus at 450 Boylston St (@marcus_k). Never made me feel anxious.",
        person_aliases=["Marcus"],
    )
    assert benign.safety_alert_detected is False
    assert all(f.tier != "safety_alert" for f in benign.flags)
    assert "post_date_anxiety" not in {f.code for f in benign.flags}


def test_nlp_extractor_detects_tier2_safety_alerts() -> None:
    extractor = LocalHybridFlagExtractor()
    text = (
        "He checked my phone when I stepped away, demanded my location sharing, "
        "and kept pushing after I said no."
    )
    res = extractor.extract(text)
    assert res.safety_alert_detected is True
    safety_codes = {f.code for f in res.flags if f.tier == "safety_alert"}
    assert "controlling_behavior" in safety_codes or "coercion_boundary_violation" in safety_codes


def test_note_cipher_encrypts_and_decrypts_cleanly() -> None:
    key = Fernet.generate_key().decode("ascii")
    cipher = NoteCipher(key)
    secret_note = "Felt very calm after talking about our family goals."
    token = cipher.encrypt(secret_note)
    assert token != secret_note
    assert "family goals" not in token
    assert cipher.decrypt(token) == secret_note
