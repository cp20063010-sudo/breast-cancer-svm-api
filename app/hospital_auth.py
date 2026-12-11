"""
MediCare AI Oncology Center — Hospital Authentication, CoreAuth SSO & Clinical Records Store.
Pure Python standard-library SQLite + hashlib.scrypt + HMAC cookies (zero extra pip packages).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import urllib.error
import urllib.request
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.getenv("HOSPITAL_DATA_DIR") or (BASE_DIR / "data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = DATA_DIR / "hospital.db"

SESSION_COOKIE = "medicare_session"
SESSION_TTL_DAYS = 7
OTP_TTL_MINUTES = 15

# Default demo accounts for instant testing (seeded once on empty DB)
DEFAULT_DOCTOR_EMAIL = (os.getenv("HOSPITAL_DOCTOR_EMAIL") or "bacsi@medicare-ai.vn").strip().lower()
DEFAULT_DOCTOR_PASSWORD = (os.getenv("HOSPITAL_DOCTOR_PASSWORD") or "Doctor@2026!").strip()
DEFAULT_PATIENT_EMAIL = (os.getenv("HOSPITAL_PATIENT_EMAIL") or "benhnhan@medicare-ai.vn").strip().lower()
DEFAULT_PATIENT_PASSWORD = (os.getenv("HOSPITAL_PATIENT_PASSWORD") or "Patient@2026!").strip()

# CoreAuth AI Hub SSO integration settings (Kiểu 1)
COREAUTH_HUB_URL = (os.getenv("COREAUTH_HUB_URL") or "https://coreauth-hub.onrender.com").rstrip("/")
COREAUTH_APP_ID = (os.getenv("COREAUTH_APP_ID") or "breast-cancer").strip()
COREAUTH_APP_SECRET = (os.getenv("COREAUTH_APP_SECRET") or "").strip()

DOCTORS_DIRECTORY = [
    {
        "id": "doc-lan-anh",
        "name": "TS. BS. Nguyễn Lan Anh",
        "title": "Trưởng khoa Ung bướu Tuyến vú",
        "specialty": "Chẩn đoán hình ảnh & Sinh thiết FNA",
        "experience": "16 năm kinh nghiệm",
        "schedule": "Thứ 2 – Thứ 6 · 08:00 – 17:00",
        "badge": "Chuyên gia đầu ngành",
        "avatar_initials": "LA",
    },
    {
        "id": "doc-minh-quan",
        "name": "BS. CKII. Trần Minh Quân",
        "title": "Phó trưởng khoa Giải phẫu bệnh",
        "specialty": "Tế bào học tuyến vú & Đọc mẫu SVM",
        "experience": "12 năm kinh nghiệm",
        "schedule": "Thứ 2 – Thứ 7 · 08:30 – 16:30",
        "badge": "Giải phẫu bệnh",
        "avatar_initials": "MQ",
    },
    {
        "id": "doc-thu-ha",
        "name": "ThS. BS. Lê Thu Hà",
        "title": "Bác sĩ Tư vấn Sàng lọc Sớm",
        "specialty": "Tư vấn nguy cơ & Theo dõi định kỳ",
        "experience": "9 năm kinh nghiệm",
        "schedule": "Hằng ngày · 09:00 – 20:00",
        "badge": "Tư vấn Video Online",
        "avatar_initials": "TH",
    },
    {
        "id": "doc-hoang-nam",
        "name": "BS. CKI. Phạm Hoàng Nam",
        "title": "Bác sĩ Ngoại Ung bướu",
        "specialty": "Hội chẩn phác đồ & Chăm sóc sau sàng lọc",
        "experience": "11 năm kinh nghiệm",
        "schedule": "Thứ 3 – Chủ nhật · 13:30 – 20:30",
        "badge": "Hội chẩn chuyên sâu",
        "avatar_initials": "HN",
    },
]


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def utcnow_iso() -> str:
    return utcnow().isoformat()


def hash_password(plain: str) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(plain.encode("utf-8"), salt=salt, n=16384, r=8, p=1, dklen=32)
    return "scrypt$" + base64.b64encode(salt).decode("ascii") + "$" + base64.b64encode(dk).decode("ascii")


def verify_password(plain: str, stored: str) -> bool:
    try:
        scheme, salt_b64, dk_b64 = stored.split("$", 2)
        if scheme != "scrypt":
            return False
        salt = base64.b64decode(salt_b64)
        expected = base64.b64decode(dk_b64)
        actual = hashlib.scrypt(plain.encode("utf-8"), salt=salt, n=16384, r=8, p=1, dklen=32)
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


def sha256_hex(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@contextmanager
def get_conn():
    conn = sqlite3.connect(str(DB_PATH), timeout=10.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_hospital_db() -> None:
    with get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                email TEXT UNIQUE NOT NULL,
                full_name TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'patient',
                department TEXT NOT NULL DEFAULT '',
                password_hash TEXT NOT NULL,
                auth_provider TEXT NOT NULL DEFAULT 'local',
                is_active INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                last_login_at TEXT
            );

            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                token_hash TEXT UNIQUE NOT NULL,
                device_info TEXT NOT NULL DEFAULT '',
                ip_address TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                revoked_at TEXT
            );
            CREATE INDEX IF NOT EXISTS ix_sessions_token ON sessions(token_hash);

            CREATE TABLE IF NOT EXISTS password_resets (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                code_hash TEXT NOT NULL,
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                used_at TEXT
            );

            CREATE TABLE IF NOT EXISTS screening_records (
                id TEXT PRIMARY KEY,
                case_code TEXT UNIQUE NOT NULL,
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                predicted_class INTEGER NOT NULL,
                predicted_label TEXT NOT NULL,
                probability_malignant REAL NOT NULL,
                probability_benign REAL NOT NULL,
                decision_threshold REAL NOT NULL DEFAULT 0.5,
                risk_tier TEXT NOT NULL,
                features_json TEXT NOT NULL,
                top_anomalies_json TEXT NOT NULL DEFAULT '[]',
                clinical_notes TEXT NOT NULL DEFAULT '',
                model_version TEXT NOT NULL DEFAULT '1.0.0',
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS ix_records_user ON screening_records(user_id, created_at DESC);

            CREATE TABLE IF NOT EXISTS appointments (
                id TEXT PRIMARY KEY,
                booking_code TEXT UNIQUE NOT NULL,
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                doctor_id TEXT NOT NULL,
                doctor_name TEXT NOT NULL,
                specialty TEXT NOT NULL,
                consult_type TEXT NOT NULL,
                slot_date TEXT NOT NULL,
                slot_time TEXT NOT NULL,
                case_code TEXT NOT NULL DEFAULT '',
                note TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'confirmed',
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS ix_appts_user ON appointments(user_id, created_at DESC);
            """
        )

        # Seed default Doctor & Patient demo accounts if missing
        now = utcnow_iso()
        if not conn.execute("SELECT 1 FROM users WHERE email = ?", (DEFAULT_DOCTOR_EMAIL,)).fetchone():
            conn.execute(
                """
                INSERT INTO users (id, email, full_name, role, department, password_hash, auth_provider, created_at)
                VALUES (?, ?, ?, 'doctor', 'Khoa Ung bướu & Chẩn đoán AI', ?, 'local', ?)
                """,
                (str(uuid.uuid4()), DEFAULT_DOCTOR_EMAIL, "BS. Nguyễn Lan Anh", hash_password(DEFAULT_DOCTOR_PASSWORD), now),
            )

        if not conn.execute("SELECT 1 FROM users WHERE email = ?", (DEFAULT_PATIENT_EMAIL,)).fetchone():
            conn.execute(
                """
                INSERT INTO users (id, email, full_name, role, department, password_hash, auth_provider, created_at)
                VALUES (?, ?, ?, 'patient', 'Hồ sơ Sàng lọc Trực tuyến', ?, 'local', ?)
                """,
                (str(uuid.uuid4()), DEFAULT_PATIENT_EMAIL, "Nguyễn Minh Thư", hash_password(DEFAULT_PATIENT_PASSWORD), now),
            )


def serialize_user(row: sqlite3.Row | dict[str, Any] | None) -> dict[str, Any] | None:
    if row is None:
        return None
    d = dict(row)
    return {
        "id": d["id"],
        "email": d["email"],
        "full_name": d["full_name"],
        "role": d["role"],
        "department": d.get("department", ""),
        "auth_provider": d.get("auth_provider", "local"),
        "created_at": d.get("created_at"),
        "last_login_at": d.get("last_login_at"),
    }


def create_user(
    full_name: str,
    email: str,
    password: str,
    role: str = "patient",
    department: str = "",
    auth_provider: str = "local",
) -> dict[str, Any]:
    clean_email = email.strip().lower()
    clean_role = role if role in ("doctor", "patient") else "patient"
    dept = department.strip() or (
        "Khoa Chẩn đoán Sàng lọc AI" if clean_role == "doctor" else "Hồ sơ Sàng lọc Trực tuyến"
    )
    uid = str(uuid.uuid4())
    now = utcnow_iso()
    with get_conn() as conn:
        exists = conn.execute("SELECT 1 FROM users WHERE email = ?", (clean_email,)).fetchone()
        if exists:
            raise ValueError("EMAIL_EXISTS")
        conn.execute(
            """
            INSERT INTO users (id, email, full_name, role, department, password_hash, auth_provider, created_at, last_login_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (uid, clean_email, full_name.strip(), clean_role, dept, hash_password(password), auth_provider, now, now),
        )
        row = conn.execute("SELECT * FROM users WHERE id = ?", (uid,)).fetchone()
    return serialize_user(row) or {}


def authenticate_user(email: str, password: str) -> dict[str, Any] | None:
    clean_email = email.strip().lower()
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM users WHERE email = ? AND is_active = 1", (clean_email,)).fetchone()
        if not row or not verify_password(password, row["password_hash"]):
            return None
        conn.execute("UPDATE users SET last_login_at = ? WHERE id = ?", (utcnow_iso(), row["id"]))
        row = conn.execute("SELECT * FROM users WHERE id = ?", (row["id"],)).fetchone()
    return serialize_user(row)


def upsert_sso_user(email: str, full_name: str, hub_role: str) -> dict[str, Any]:
    clean_email = email.strip().lower()
    mapped_role = "doctor" if hub_role in ("admin", "researcher") else "patient"
    now = utcnow_iso()
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM users WHERE email = ?", (clean_email,)).fetchone()
        if row:
            conn.execute(
                "UPDATE users SET full_name = ?, last_login_at = ?, auth_provider = 'coreauth-sso' WHERE id = ?",
                (full_name.strip() or row["full_name"], now, row["id"]),
            )
            row = conn.execute("SELECT * FROM users WHERE id = ?", (row["id"],)).fetchone()
            return serialize_user(row) or {}
        uid = str(uuid.uuid4())
        dept = "Bác sĩ liên thông CoreAuth SSO" if mapped_role == "doctor" else "Bệnh nhân liên thông CoreAuth SSO"
        conn.execute(
            """
            INSERT INTO users (id, email, full_name, role, department, password_hash, auth_provider, created_at, last_login_at)
            VALUES (?, ?, ?, ?, ?, ?, 'coreauth-sso', ?, ?)
            """,
            (uid, clean_email, full_name.strip() or clean_email.split("@")[0], mapped_role, dept, hash_password(secrets.token_urlsafe(24)), now, now),
        )
        row = conn.execute("SELECT * FROM users WHERE id = ?", (uid,)).fetchone()
        return serialize_user(row) or {}


def create_session(user_id: str, device_info: str = "", ip_address: str = "") -> str:
    raw_token = secrets.token_urlsafe(32)
    now = utcnow()
    exp = now + timedelta(days=SESSION_TTL_DAYS)
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO sessions (id, user_id, token_hash, device_info, ip_address, created_at, expires_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (str(uuid.uuid4()), user_id, sha256_hex(raw_token), device_info[:220], ip_address[:64], now.isoformat(), exp.isoformat()),
        )
    return raw_token


def get_user_by_session(raw_token: str | None) -> dict[str, Any] | None:
    if not raw_token:
        return None
    now_iso = utcnow_iso()
    with get_conn() as conn:
        row = conn.execute(
            """
            SELECT u.*
            FROM sessions s
            JOIN users u ON u.id = s.user_id
            WHERE s.token_hash = ?
              AND s.revoked_at IS NULL
              AND s.expires_at > ?
              AND u.is_active = 1
            """,
            (sha256_hex(raw_token), now_iso),
        ).fetchone()
    return serialize_user(row)


def revoke_session(raw_token: str | None) -> None:
    if not raw_token:
        return
    with get_conn() as conn:
        conn.execute("UPDATE sessions SET revoked_at = ? WHERE token_hash = ?", (utcnow_iso(), sha256_hex(raw_token)))


def request_password_reset(email: str) -> tuple[bool, str | None]:
    clean_email = email.strip().lower()
    with get_conn() as conn:
        user = conn.execute("SELECT id, email FROM users WHERE email = ? AND is_active = 1", (clean_email,)).fetchone()
        if not user:
            return False, None
        code = f"{secrets.randbelow(1_000_000):06d}"
        now = utcnow()
        exp = now + timedelta(minutes=OTP_TTL_MINUTES)
        conn.execute(
            "UPDATE password_resets SET used_at = ? WHERE user_id = ? AND used_at IS NULL",
            (now.isoformat(), user["id"]),
        )
        conn.execute(
            """
            INSERT INTO password_resets (id, user_id, code_hash, created_at, expires_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (str(uuid.uuid4()), user["id"], sha256_hex(code), now.isoformat(), exp.isoformat()),
        )
    return True, code


def complete_password_reset(email: str, code: str, new_password: str) -> bool:
    clean_email = email.strip().lower()
    now_iso = utcnow_iso()
    with get_conn() as conn:
        user = conn.execute("SELECT id FROM users WHERE email = ? AND is_active = 1", (clean_email,)).fetchone()
        if not user:
            return False
        token = conn.execute(
            """
            SELECT id FROM password_resets
            WHERE user_id = ? AND code_hash = ? AND used_at IS NULL AND expires_at > ?
            ORDER BY created_at DESC LIMIT 1
            """,
            (user["id"], sha256_hex(code.strip()), now_iso),
        ).fetchone()
        if not token:
            return False
        conn.execute("UPDATE password_resets SET used_at = ? WHERE id = ?", (now_iso, token["id"]))
        conn.execute("UPDATE users SET password_hash = ? WHERE id = ?", (hash_password(new_password), user["id"]))
        conn.execute("UPDATE sessions SET revoked_at = ? WHERE user_id = ? AND revoked_at IS NULL", (now_iso, user["id"]))
    return True


def exchange_coreauth_ticket(ticket: str) -> dict[str, Any]:
    if not COREAUTH_APP_SECRET:
        raise RuntimeError("Chưa cấu hình biến môi trường COREAUTH_APP_SECRET trên Render.")
    url = f"{COREAUTH_HUB_URL}/api/sso/exchange"
    payload = json.dumps(
        {"ticket": ticket, "app_id": COREAUTH_APP_ID, "client_secret": COREAUTH_APP_SECRET}
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"CoreAuth SSO từ chối vé (HTTP {exc.code}): {body[:160]}") from exc
    except Exception as exc:
        raise RuntimeError(f"Không kết nối được CoreAuth Hub: {exc}") from exc


# ---------------------------------------------------------------------------
# Screening Records (Anonymous Case Codes HS-YYYY-XXXX) & Tele-Consults
# ---------------------------------------------------------------------------


def save_screening_record(
    user_id: str,
    predicted_class: int,
    predicted_label: str,
    probability_malignant: float,
    probability_benign: float,
    decision_threshold: float,
    risk_tier: str,
    features: dict[str, float],
    top_anomalies: list[dict[str, Any]],
    clinical_notes: str,
    model_version: str,
) -> dict[str, Any]:
    rec_id = str(uuid.uuid4())
    case_code = f"HS-{utcnow().strftime('%Y%m')}-{secrets.token_hex(2).upper()}"
    now = utcnow_iso()
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO screening_records (
                id, case_code, user_id, predicted_class, predicted_label,
                probability_malignant, probability_benign, decision_threshold,
                risk_tier, features_json, top_anomalies_json, clinical_notes,
                model_version, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                rec_id,
                case_code,
                user_id,
                int(predicted_class),
                predicted_label,
                float(probability_malignant),
                float(probability_benign),
                float(decision_threshold),
                risk_tier,
                json.dumps(features, ensure_ascii=False),
                json.dumps(top_anomalies, ensure_ascii=False),
                clinical_notes.strip()[:1000],
                model_version,
                now,
            ),
        )
        row = conn.execute("SELECT * FROM screening_records WHERE id = ?", (rec_id,)).fetchone()
    return _format_record(row)


def _format_record(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    return {
        "id": d["id"],
        "case_code": d["case_code"],
        "user_id": d["user_id"],
        "predicted_class": d["predicted_class"],
        "predicted_label": d["predicted_label"],
        "probability_malignant": d["probability_malignant"],
        "probability_benign": d["probability_benign"],
        "decision_threshold": d["decision_threshold"],
        "risk_tier": d["risk_tier"],
        "features": json.loads(d["features_json"]),
        "top_anomalies": json.loads(d["top_anomalies_json"]),
        "clinical_notes": d["clinical_notes"],
        "model_version": d["model_version"],
        "created_at": d["created_at"],
    }


def list_screening_records(user: dict[str, Any], limit: int = 60) -> list[dict[str, Any]]:
    with get_conn() as conn:
        if user.get("role") == "doctor":
            rows = conn.execute(
                "SELECT * FROM screening_records ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM screening_records WHERE user_id = ? ORDER BY created_at DESC LIMIT ?",
                (user["id"], limit),
            ).fetchall()
    return [_format_record(r) for r in rows]


def update_record_note(record_id: str, user: dict[str, Any], clinical_notes: str) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM screening_records WHERE id = ?", (record_id,)).fetchone()
        if not row:
            return None
        if user.get("role") != "doctor" and row["user_id"] != user["id"]:
            return None
        conn.execute(
            "UPDATE screening_records SET clinical_notes = ? WHERE id = ?",
            (clinical_notes.strip()[:1000], record_id),
        )
        row = conn.execute("SELECT * FROM screening_records WHERE id = ?", (record_id,)).fetchone()
    return _format_record(row)


def delete_screening_record(record_id: str, user: dict[str, Any]) -> bool:
    with get_conn() as conn:
        row = conn.execute("SELECT user_id FROM screening_records WHERE id = ?", (record_id,)).fetchone()
        if not row:
            return False
        if user.get("role") != "doctor" and row["user_id"] != user["id"]:
            return False
        conn.execute("DELETE FROM screening_records WHERE id = ?", (record_id,))
    return True


def create_appointment(
    user_id: str,
    doctor_id: str,
    consult_type: str,
    slot_date: str,
    slot_time: str,
    case_code: str = "",
    note: str = "",
) -> dict[str, Any]:
    doc = next((d for d in DOCTORS_DIRECTORY if d["id"] == doctor_id), DOCTORS_DIRECTORY[0])
    appt_id = str(uuid.uuid4())
    booking_code = f"LH-{utcnow().strftime('%m%d')}-{secrets.token_hex(2).upper()}"
    now = utcnow_iso()
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO appointments (
                id, booking_code, user_id, doctor_id, doctor_name, specialty,
                consult_type, slot_date, slot_time, case_code, note, status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'confirmed', ?)
            """,
            (
                appt_id,
                booking_code,
                user_id,
                doc["id"],
                doc["name"],
                doc["specialty"],
                consult_type.strip()[:80],
                slot_date.strip()[:20],
                slot_time.strip()[:20],
                case_code.strip()[:40],
                note.strip()[:500],
                now,
            ),
        )
        row = conn.execute("SELECT * FROM appointments WHERE id = ?", (appt_id,)).fetchone()
    return dict(row)


def list_appointments(user: dict[str, Any]) -> list[dict[str, Any]]:
    with get_conn() as conn:
        if user.get("role") == "doctor":
            rows = conn.execute("SELECT * FROM appointments ORDER BY created_at DESC LIMIT 40").fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM appointments WHERE user_id = ? ORDER BY created_at DESC LIMIT 40",
                (user["id"],),
            ).fetchall()
    return [dict(r) for r in rows]


def cancel_appointment(appt_id: str, user: dict[str, Any]) -> bool:
    with get_conn() as conn:
        row = conn.execute("SELECT user_id FROM appointments WHERE id = ?", (appt_id,)).fetchone()
        if not row:
            return False
        if user.get("role") != "doctor" and row["user_id"] != user["id"]:
            return False
        conn.execute("UPDATE appointments SET status = 'cancelled' WHERE id = ?", (appt_id,))
    return True


def get_hospital_stats(user: dict[str, Any]) -> dict[str, Any]:
    records = list_screening_records(user, limit=200)
    appts = list_appointments(user)
    total = len(records)
    high_risk = sum(1 for r in records if r["risk_tier"] == "high")
    benign = sum(1 for r in records if r["risk_tier"] == "low")
    borderline = total - high_risk - benign
    upcoming_appts = sum(1 for a in appts if a["status"] == "confirmed")
    return {
        "total_records": total,
        "high_risk_count": high_risk,
        "borderline_count": borderline,
        "benign_count": benign,
        "upcoming_appointments": upcoming_appts,
        "sso_configured": bool(COREAUTH_APP_SECRET),
        "coreauth_hub_url": COREAUTH_HUB_URL,
    }
