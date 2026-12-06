"""End-to-end API, privacy isolation, encryption, signal gate, and personalization tests."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from cryptography.fernet import Fernet
from starlette.testclient import TestClient

from backend.app import create_app
from backend.config import PROJECT_ROOT, Settings


def _build_test_client(tmp_path: Path) -> tuple[TestClient, Path]:
    db_path = tmp_path / "test_datelens.db"
    cfg = Settings(
        database_url=f"sqlite:///{db_path}",
        secret_key="test-jwt-secret-key-for-datelens-e2e-suite",
        encryption_key=Fernet.generate_key().decode("ascii"),
        model_artifact_path=PROJECT_ROOT / "ml" / "artifacts" / "datelens_models.pkl",
        metrics_path=PROJECT_ROOT / "ml" / "artifacts" / "metrics.json",
        frontend_dir=PROJECT_ROOT / "frontend",
    )
    app = create_app(cfg)
    return TestClient(app), db_path


def test_demo_seed_quadrants_and_reset(tmp_path: Path) -> None:
    client, _ = _build_test_client(tmp_path)
    assert client.get("/").status_code == 200
    assert client.get("/api/model-card").status_code == 200

    res = client.post("/api/auth/demo")
    assert res.status_code == 200
    token = res.json()["token"]
    headers = {"Authorization": f"Bearer {token}"}

    people = client.get("/api/people", headers=headers).json()["people"]
    by_name = {p["nickname"]: p for p in people}

    assert by_name["Coffee Architect"]["prediction"]["quadrant"] == "potential_match"
    assert by_name["Midnight Musician"]["prediction"]["quadrant"] == "situationship_risk"
    assert by_name["Sunday Runner"]["prediction"]["gate_locked"] is True
    assert by_name["Sunday Runner"]["prediction"]["signal_progress"]["logged"] == 2
    assert by_name["Vague Texter"]["prediction"]["quadrant"] == "pass"

    # Mutate demo account and verify reset restores baseline
    client.post(
        "/api/people",
        headers=headers,
        json={"nickname": "Temp Person", "met_context": "Cafe", "values_alignment_initial": 3.0},
    )
    assert "Temp Person" in {
        p["nickname"] for p in client.get("/api/people", headers=headers).json()["people"]
    }
    reset_res = client.post("/api/auth/demo/reset")
    assert reset_res.status_code == 200
    new_token = reset_res.json()["token"]
    restored_names = {
        p["nickname"]
        for p in client.get("/api/people", headers={"Authorization": f"Bearer {new_token}"}).json()["people"]
    }
    assert "Temp Person" not in restored_names
    assert "Coffee Architect" in restored_names


def test_signal_gate_encryption_flag_override_and_safety_override(tmp_path: Path) -> None:
    client, db_path = _build_test_client(tmp_path)

    reg = client.post(
        "/api/auth/register",
        json={
            "email": "alice@example.com",
            "display_name": "Alice",
            "password": "securepassword123",
            "opt_in_global_learning": False,
        },
    )
    assert reg.status_code == 201
    headers = {"Authorization": f"Bearer {reg.json()['token']}"}

    # Create connection
    p_res = client.post(
        "/api/people",
        headers=headers,
        json={"nickname": "Sam", "met_context": "Art class", "values_alignment_initial": 4.5},
    )
    assert p_res.status_code == 201
    pid = p_res.json()["person"]["id"]

    # Date 1 & Date 2 stay locked behind the 3-date gate
    secret_prose = "Showed up on time, asked thoughtful questions, and felt very calm."
    d1 = client.post(
        f"/api/people/{pid}/entries",
        headers=headers,
        json={
            "energy_score": 4.5,
            "consistency_score": 4.5,
            "safety_score": 4.5,
            "spark_score": 4.0,
            "reciprocity_score": 4.5,
            "values_score": 4.5,
            "note": secret_prose,
        },
    ).json()["person"]
    assert d1["prediction"]["gate_locked"] is True
    assert d1["prediction"]["health_score"] is None
    assert len(d1["flags"]) >= 1

    # Inspect SQLite directly: journal note MUST be Fernet ciphertext, never plaintext
    conn = sqlite3.connect(str(db_path))
    rows = conn.execute("SELECT encrypted_note FROM date_entries WHERE person_id = ?", (pid,)).fetchall()
    conn.close()
    assert len(rows) == 1
    assert rows[0][0].startswith("gAAAA")
    assert "thoughtful questions" not in rows[0][0]

    # Date 2 still locked
    d2 = client.post(
        f"/api/people/{pid}/entries",
        headers=headers,
        json={
            "energy_score": 4.4,
            "consistency_score": 4.5,
            "safety_score": 4.6,
            "spark_score": 4.1,
            "reciprocity_score": 4.5,
            "values_score": 4.5,
            "note": "Remembered what I shared last week and respected my boundary immediately.",
        },
    ).json()["person"]
    assert d2["prediction"]["gate_locked"] is True

    # Date 3 unlocks predictions -> potential_match
    d3 = client.post(
        f"/api/people/{pid}/entries",
        headers=headers,
        json={
            "energy_score": 4.5,
            "consistency_score": 4.6,
            "safety_score": 4.6,
            "spark_score": 4.2,
            "reciprocity_score": 4.5,
            "values_score": 4.6,
            "note": "Confirmed plans ahead of time and kept word.",
        },
    ).json()["person"]
    assert d3["prediction"]["gate_locked"] is False
    assert d3["prediction"]["quadrant"] == "potential_match"
    assert d3["entries"][0]["note"] == secret_prose

    # Add Date 4 with a Tier-2 safety signal -> must block potential_match and surface safety resources
    d4 = client.post(
        f"/api/people/{pid}/entries",
        headers=headers,
        json={
            "energy_score": 4.5,
            "consistency_score": 4.6,
            "safety_score": 4.6,
            "spark_score": 4.2,
            "reciprocity_score": 4.5,
            "values_score": 4.6,
            "note": "He checked my phone when I left the room and demanded my location sharing.",
        },
    ).json()["person"]
    assert d4["prediction"]["safety_override_active"] is True
    assert d4["prediction"]["quadrant"] != "potential_match"
    assert len(d4["prediction"]["safety_resources"]) >= 2

    # User flag override toggles dismissed state and updates personal weights
    safety_flag = next(f for f in d4["flags"] if f["tier"] == "safety_alert")
    toggled = client.post(f"/api/flags/{safety_flag['id']}/toggle", headers=headers)
    assert toggled.status_code == 200
    assert toggled.json()["dismissed"] is True


def test_opt_in_anonymized_snapshot_isolation_and_hard_delete(tmp_path: Path) -> None:
    client, db_path = _build_test_client(tmp_path)

    # User A (opted OUT)
    tok_a = client.post(
        "/api/auth/register",
        json={
            "email": "usera@example.com",
            "display_name": "UserA",
            "password": "password123",
            "opt_in_global_learning": False,
        },
    ).json()["token"]
    hdr_a = {"Authorization": f"Bearer {tok_a}"}

    # User B (opted IN)
    tok_b = client.post(
        "/api/auth/register",
        json={
            "email": "userb@example.com",
            "display_name": "UserB",
            "password": "password123",
            "opt_in_global_learning": True,
        },
    ).json()["token"]
    hdr_b = {"Authorization": f"Bearer {tok_b}"}

    # Retrospective onboarding for User A (opted OUT -> 0 anonymized snapshots)
    retro_res = client.post(
        "/api/onboarding/retrospective",
        headers=hdr_a,
        json={
            "items": [
                {
                    "nickname": "Past Ex A",
                    "outcome_healthy": 0,
                    "duration_days": 45,
                    "mean_consistency": 2.0,
                    "mean_safety": 2.2,
                    "mean_spark": 4.5,
                    "outcome_reason": "Hot and cold",
                }
            ]
        },
    )
    assert retro_res.status_code == 201
    assert retro_res.json()["model_weights"]["n_retrospective"] == 1
    assert retro_res.json()["model_weights"]["effective_sample_size"] == 0.6

    # Check user isolation: User B cannot view User A's person
    pa_id = client.get("/api/people", headers=hdr_a).json()["people"][0]["id"]
    assert client.get(f"/api/people/{pa_id}", headers=hdr_b).status_code == 404

    # User B logs a live outcome -> writes 1 anonymized snapshot without user_id or text
    pb_id = client.post(
        "/api/people",
        headers=hdr_b,
        json={"nickname": "Chris Private", "met_context": "Cafe", "values_alignment_initial": 3.0},
    ).json()["person"]["id"]
    client.post(
        f"/api/people/{pb_id}/entries",
        headers=hdr_b,
        json={
            "energy_score": 2.0,
            "consistency_score": 2.0,
            "safety_score": 2.0,
            "spark_score": 4.0,
            "note": "Chris Private ghosted after plans.",
        },
    )
    out_res = client.post(
        f"/api/people/{pb_id}/outcome",
        headers=hdr_b,
        json={
            "outcome_status": "ended",
            "outcome_healthy": 0,
            "outcome_duration_days": 30,
            "outcome_reason": "Inconsistent",
        },
    )
    assert out_res.status_code == 200
    assert out_res.json()["anonymized_snapshot_recorded"] is True

    conn = sqlite3.connect(str(db_path))
    snaps = conn.execute("SELECT features_json, healthy_fit, duration_days FROM anonymized_feature_snapshots").fetchall()
    cols = [r[1] for r in conn.execute("PRAGMA table_info(anonymized_feature_snapshots)").fetchall()]
    assert "user_id" not in cols
    assert "person_id" not in cols
    assert len(snaps) == 1
    assert "Chris" not in snaps[0][0]
    assert "ghosted" not in snaps[0][0]

    # Hard delete User B account -> cascades people, entries, weights
    del_res = client.delete("/api/me", headers=hdr_b)
    assert del_res.status_code == 200
    assert client.get("/api/me", headers=hdr_b).status_code == 401
    remaining_b_people = conn.execute("SELECT COUNT(*) FROM people WHERE nickname = 'Chris Private'").fetchone()[0]
    conn.close()
    assert remaining_b_people == 0


def test_insights_common_flags_respects_dismissal_and_retro_notes(tmp_path: Path) -> None:
    client, _ = _build_test_client(tmp_path)

    reg = client.post(
        "/api/auth/register",
        json={
            "email": "flags@example.com",
            "display_name": "FlagsUser",
            "password": "securepassword123",
            "opt_in_global_learning": False,
        },
    )
    assert reg.status_code == 201
    headers = {"Authorization": f"Bearer {reg.json()['token']}"}

    # Add a live person with a clear green flag note
    p_res = client.post(
        "/api/people",
        headers=headers,
        json={"nickname": "Taylor", "met_context": "Coffee shop", "values_alignment_initial": 4.5},
    )
    pid = p_res.json()["person"]["id"]
    entry_res = client.post(
        f"/api/people/{pid}/entries",
        headers=headers,
        json={
            "energy_score": 4.5,
            "consistency_score": 4.8,
            "safety_score": 4.7,
            "spark_score": 4.2,
            "reciprocity_score": 4.5,
            "values_score": 4.5,
            "note": "Showed up on time, kept their word, and respected my boundary right away.",
        },
    ).json()["person"]
    assert len(entry_res["flags"]) >= 1

    # Add a retrospective past experience with a red-flag ending note
    retro = client.post(
        "/api/onboarding/retrospective",
        headers=headers,
        json={
            "items": [
                {
                    "nickname": "Flaky Past",
                    "outcome_healthy": 0,
                    "duration_days": 20,
                    "stage_reached": "one_date",
                    "mean_consistency": 1.8,
                    "mean_safety": 2.1,
                    "mean_spark": 3.5,
                    "outcome_reason": "Cancelled last minute twice and ghosted for days.",
                }
            ]
        },
    )
    assert retro.status_code == 201

    ins = client.get("/api/insights/me", headers=headers)
    assert ins.status_code == 200
    pa = ins.json()["pattern_analytics"]
    assert len(pa["common_flags"]) >= 2
    assert pa["common_flags_summary"]["green_total"] >= 1
    assert pa["common_flags_summary"]["red_total"] >= 1

    # Dismissing a live flag removes it from common_flags count
    first_flag = entry_res["flags"][0]
    before_total = (
        pa["common_flags_summary"]["green_total"]
        + pa["common_flags_summary"]["red_total"]
        + pa["common_flags_summary"]["safety_total"]
    )
    client.post(f"/api/flags/{first_flag['id']}/toggle", headers=headers)
    after_pa = client.get("/api/insights/me", headers=headers).json()["pattern_analytics"]
    after_total = (
        after_pa["common_flags_summary"]["green_total"]
        + after_pa["common_flags_summary"]["red_total"]
        + after_pa["common_flags_summary"]["safety_total"]
    )
    assert after_total == before_total - 1
