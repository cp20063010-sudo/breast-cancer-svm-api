"""
MediCare AI Oncology Center — Dual-Engine DB (Dedicated Neon PostgreSQL `da2_cancer.*` + Local SQLite),
CoreAuth RS256 JWKS Stateless Verification & Clinical Records Store.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import ssl
import threading
import time
import urllib.error
import urllib.request
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

try:
    import psycopg
    from psycopg.rows import dict_row
except ImportError:  # pragma: no cover - local SQLite fallback when psycopg is not installed
    psycopg = None
    dict_row = None

try:
    import jwt as pyjwt
except ImportError:  # pragma: no cover
    pyjwt = None

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.getenv("HOSPITAL_DATA_DIR") or (BASE_DIR / "data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = DATA_DIR / "hospital.db"

PG_SCHEMA = (os.getenv("DA2_DB_SCHEMA") or "da2_cancer").strip() or "da2_cancer"


def _normalize_pg_url(raw: str) -> str:
    clean = (raw or "").strip()
    if clean.lower().startswith("psql "):
        clean = clean[5:].strip()
    if len(clean) >= 2 and clean[0] == clean[-1] and clean[0] in ("'", '"'):
        clean = clean[1:-1].strip()
    if clean.startswith("postgresql+psycopg://"):
        clean = clean.replace("postgresql+psycopg://", "postgresql://", 1)
    elif clean.startswith("postgres://"):
        clean = clean.replace("postgres://", "postgresql://", 1)
    if clean.startswith("postgresql://") and ("neon.tech" in clean or "render.com" in clean) and "sslmode=" not in clean:
        sep = "&" if "?" in clean else "?"
        clean = f"{clean}{sep}sslmode=require"
    return clean


def _extract_safe_host(url: str) -> str:
    if not url:
        return f"sqlite:{DB_PATH.name}"
    parsed = urlparse(url)
    host = parsed.hostname or "postgres"
    dbname = (parsed.path or "").lstrip("/") or "neondb"
    return f"{host}/{dbname}"


RAW_DB_URL = _normalize_pg_url(os.getenv("DATABASE_URL") or os.getenv("DA2_DATABASE_URL") or "")
IS_POSTGRES = RAW_DB_URL.startswith("postgresql://") and psycopg is not None
DB_HOST = _extract_safe_host(RAW_DB_URL) if IS_POSTGRES else f"sqlite:data/{DB_PATH.name}"
T = f"{PG_SCHEMA}." if IS_POSTGRES else ""

SESSION_COOKIE = "medicare_session"
SSO_JWT_COOKIE = "coreauth_app_access"
SESSION_TTL_DAYS = 7
OTP_TTL_MINUTES = 15
JWKS_CACHE_TTL = 21600  # 6 hours RAM cache for stateless RS256 verification

# Default demo accounts for instant testing (seeded once on empty DB)
DEFAULT_DOCTOR_EMAIL = (os.getenv("HOSPITAL_DOCTOR_EMAIL") or "bacsi@medicare-ai.vn").strip().lower()
DEFAULT_DOCTOR_PASSWORD = (os.getenv("HOSPITAL_DOCTOR_PASSWORD") or "Doctor@2026!").strip()
DEFAULT_PATIENT_EMAIL = (os.getenv("HOSPITAL_PATIENT_EMAIL") or "benhnhan@medicare-ai.vn").strip().lower()
DEFAULT_PATIENT_PASSWORD = (os.getenv("HOSPITAL_PATIENT_PASSWORD") or "Patient@2026!").strip()

# CoreAuth AI Hub SSO integration settings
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

_JWKS_LOCK = threading.Lock()
_JWKS_KEYS: dict[str, Any] = {}
_JWKS_TS = 0.0


def _ssl_ctx() -> ssl.SSLContext:
    for mod_name in ("certifi", "pip._vendor.certifi"):
        try:
            mod = __import__(mod_name, fromlist=["where"])
            if mod.where():
                return ssl.create_default_context(cafile=mod.where())
        except Exception:
            continue
    return ssl.create_default_context()


_SSL_CTX = _ssl_ctx()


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


# ---------------------------------------------------------------------------
# Dual-Engine DB Wrapper (Neon PostgreSQL `da2_cancer.*` + Local SQLite)
# ---------------------------------------------------------------------------


class _DBConnWrapper:
    """Normalizes `?` placeholders and row dict conversion across SQLite and psycopg3 PostgreSQL."""

    def __init__(self, conn: Any, is_pg: bool):
        self._conn = conn
        self._is_pg = is_pg

    def execute(self, sql: str, params: tuple[Any, ...] = ()):
        if self._is_pg:
            sql = sql.replace("?", "%s")
        return self._conn.execute(sql, params) if params else self._conn.execute(sql)


@contextmanager
def get_conn():
    if IS_POSTGRES:
        raw_conn = psycopg.connect(RAW_DB_URL, row_factory=dict_row, connect_timeout=15)
        wrapper = _DBConnWrapper(raw_conn, is_pg=True)
        try:
            yield wrapper
            raw_conn.commit()
        except Exception:
            raw_conn.rollback()
            raise
        finally:
            raw_conn.close()
    else:
        raw_conn = sqlite3.connect(str(DB_PATH), timeout=10.0, check_same_thread=False)
        raw_conn.row_factory = sqlite3.Row
        raw_conn.execute("PRAGMA foreign_keys = ON")
        wrapper = _DBConnWrapper(raw_conn, is_pg=False)
        try:
            yield wrapper
            raw_conn.commit()
        except Exception:
            raw_conn.rollback()
            raise
        finally:
            raw_conn.close()


def get_db_status() -> dict[str, Any]:
    return {
        "engine": f"Neon PostgreSQL ({PG_SCHEMA}.*)" if IS_POSTGRES else "SQLite Local (data/hospital.db)",
        "is_postgres": IS_POSTGRES,
        "schema": PG_SCHEMA if IS_POSTGRES else "sqlite_local",
        "host": DB_HOST,
    }


def _sync_user_profile(conn: _DBConnWrapper, user_id: str, email: str, full_name: str, role: str, now: str) -> None:
    """Keep `da2_cancer.user_profiles` synced so Neon & CoreAuth Hub always reflect DA2 users."""
    exists = conn.execute(f"SELECT user_id FROM {T}user_profiles WHERE user_id = ?", (user_id,)).fetchone()
    if exists:
        conn.execute(
            f"UPDATE {T}user_profiles SET email = ?, full_name = ?, role = ?, last_synced_at = ? WHERE user_id = ?",
            (email, full_name, role, now, user_id),
        )
    else:
        default_cfg = json.dumps({"clinical_threshold": 0.50, "anonymize_case_code": True}, ensure_ascii=False)
        conn.execute(
            f"""
            INSERT INTO {T}user_profiles
                (user_id, email, full_name, role, project_config_json, provisioned_at, last_synced_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (user_id, email, full_name, role, default_cfg, now, now),
        )


def log_ml_record(
    user_id: str,
    model_version: str,
    summary_payload: dict[str, Any],
    latency_ms: int = 0,
    cache_hit: bool = False,
) -> None:
    """Persist an inference summary into `da2_cancer.ml_records` inside DA2's dedicated DB."""
    if not user_id:
        return
    try:
        with get_conn() as conn:
            conn.execute(
                f"""
                INSERT INTO {T}ml_records
                    (id, user_id, model_version, summary_json, latency_ms, cache_hit, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(uuid.uuid4()),
                    user_id,
                    str(model_version)[:64],
                    json.dumps(summary_payload, ensure_ascii=False)[:1500],
                    int(latency_ms),
                    1 if cache_hit else 0,
                    utcnow_iso(),
                ),
            )
    except Exception:
        pass


def init_hospital_db() -> None:
    ddl_statements = [
        f"""
        CREATE TABLE IF NOT EXISTS {T}user_profiles (
            user_id VARCHAR(36) PRIMARY KEY,
            email VARCHAR(255) NOT NULL,
            full_name VARCHAR(140) NOT NULL,
            role VARCHAR(32) NOT NULL DEFAULT 'user',
            project_config_json TEXT NOT NULL DEFAULT '{{}}',
            provisioned_at VARCHAR(48) NOT NULL,
            last_synced_at VARCHAR(48) NOT NULL
        )
        """,
        f"""
        CREATE TABLE IF NOT EXISTS {T}ml_records (
            id VARCHAR(36) PRIMARY KEY,
            user_id VARCHAR(36) NOT NULL,
            model_version VARCHAR(64) NOT NULL DEFAULT '1.0.0',
            summary_json TEXT NOT NULL DEFAULT '{{}}',
            latency_ms INTEGER NOT NULL DEFAULT 0,
            cache_hit INTEGER NOT NULL DEFAULT 0,
            created_at VARCHAR(48) NOT NULL
        )
        """,
        f"""
        CREATE TABLE IF NOT EXISTS {T}users (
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
        )
        """,
        f"""
        CREATE TABLE IF NOT EXISTS {T}sessions (
            id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL REFERENCES {T}users(id) ON DELETE CASCADE,
            token_hash TEXT UNIQUE NOT NULL,
            device_info TEXT NOT NULL DEFAULT '',
            ip_address TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            expires_at TEXT NOT NULL,
            revoked_at TEXT
        )
        """,
        f"CREATE INDEX IF NOT EXISTS ix_da2_sessions_token ON {T}sessions(token_hash)",
        f"""
        CREATE TABLE IF NOT EXISTS {T}password_resets (
            id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL REFERENCES {T}users(id) ON DELETE CASCADE,
            code_hash TEXT NOT NULL,
            created_at TEXT NOT NULL,
            expires_at TEXT NOT NULL,
            used_at TEXT
        )
        """,
        f"""
        CREATE TABLE IF NOT EXISTS {T}screening_records (
            id TEXT PRIMARY KEY,
            case_code TEXT UNIQUE NOT NULL,
            user_id TEXT NOT NULL REFERENCES {T}users(id) ON DELETE CASCADE,
            predicted_class INTEGER NOT NULL,
            predicted_label TEXT NOT NULL,
            probability_malignant DOUBLE PRECISION NOT NULL,
            probability_benign DOUBLE PRECISION NOT NULL,
            decision_threshold DOUBLE PRECISION NOT NULL DEFAULT 0.5,
            risk_tier TEXT NOT NULL,
            features_json TEXT NOT NULL,
            top_anomalies_json TEXT NOT NULL DEFAULT '[]',
            clinical_notes TEXT NOT NULL DEFAULT '',
            model_version TEXT NOT NULL DEFAULT '1.0.0',
            created_at TEXT NOT NULL
        )
        """,
        f"CREATE INDEX IF NOT EXISTS ix_da2_records_user ON {T}screening_records(user_id, created_at DESC)",
        f"""
        CREATE TABLE IF NOT EXISTS {T}appointments (
            id TEXT PRIMARY KEY,
            booking_code TEXT UNIQUE NOT NULL,
            user_id TEXT NOT NULL REFERENCES {T}users(id) ON DELETE CASCADE,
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
        )
        """,
        f"CREATE INDEX IF NOT EXISTS ix_da2_appts_user ON {T}appointments(user_id, created_at DESC)",
    ]

    with get_conn() as conn:
        if IS_POSTGRES:
            conn.execute(f"CREATE SCHEMA IF NOT EXISTS {PG_SCHEMA}")
        for stmt in ddl_statements:
            conn.execute(stmt)

        # Seed default Doctor & Patient demo accounts if missing
        now = utcnow_iso()
        if not conn.execute(f"SELECT 1 FROM {T}users WHERE email = ?", (DEFAULT_DOCTOR_EMAIL,)).fetchone():
            doc_uid = str(uuid.uuid4())
            conn.execute(
                f"""
                INSERT INTO {T}users (id, email, full_name, role, department, password_hash, auth_provider, created_at)
                VALUES (?, ?, ?, 'doctor', 'Khoa Ung bướu & Chẩn đoán AI', ?, 'local', ?)
                """,
                (doc_uid, DEFAULT_DOCTOR_EMAIL, "BS. Nguyễn Lan Anh", hash_password(DEFAULT_DOCTOR_PASSWORD), now),
            )
            _sync_user_profile(conn, doc_uid, DEFAULT_DOCTOR_EMAIL, "BS. Nguyễn Lan Anh", "doctor", now)

        if not conn.execute(f"SELECT 1 FROM {T}users WHERE email = ?", (DEFAULT_PATIENT_EMAIL,)).fetchone():
            pat_uid = str(uuid.uuid4())
            conn.execute(
                f"""
                INSERT INTO {T}users (id, email, full_name, role, department, password_hash, auth_provider, created_at)
                VALUES (?, ?, ?, 'patient', 'Hồ sơ Sàng lọc Trực tuyến', ?, 'local', ?)
                """,
                (pat_uid, DEFAULT_PATIENT_EMAIL, "Nguyễn Minh Thư", hash_password(DEFAULT_PATIENT_PASSWORD), now),
            )
            _sync_user_profile(conn, pat_uid, DEFAULT_PATIENT_EMAIL, "Nguyễn Minh Thư", "patient", now)


# ---------------------------------------------------------------------------
# Stateless CoreAuth RS256 JWKS Verification (~0.3 ms RAM verify, 0 Auth DB hit)
# ---------------------------------------------------------------------------


def _refresh_jwks(force: bool = False) -> dict[str, Any]:
    global _JWKS_KEYS, _JWKS_TS
    if pyjwt is None:
        return {}
    now = time.time()
    with _JWKS_LOCK:
        if not force and _JWKS_KEYS and (now - _JWKS_TS) < JWKS_CACHE_TTL:
            return _JWKS_KEYS
    try:
        req = urllib.request.Request(
            f"{COREAUTH_HUB_URL}/.well-known/jwks.json",
            headers={"Accept": "application/json", "User-Agent": f"DA2-MediCare/{COREAUTH_APP_ID}"},
        )
        with urllib.request.urlopen(req, timeout=8.0, context=_SSL_CTX) as resp:
            doc = json.loads(resp.read().decode("utf-8"))
        parsed = {}
        for jwk_item in doc.get("keys") or []:
            kid = jwk_item.get("kid")
            if kid:
                parsed[kid] = pyjwt.algorithms.RSAAlgorithm.from_jwk(json.dumps(jwk_item))
        with _JWKS_LOCK:
            _JWKS_KEYS = parsed
            _JWKS_TS = now
            return _JWKS_KEYS
    except Exception:
        with _JWKS_LOCK:
            return _JWKS_KEYS


def verify_coreauth_jwt(token: str | None) -> dict[str, Any] | None:
    if not token or pyjwt is None:
        return None
    try:
        header = pyjwt.get_unverified_header(token)
        kid = header.get("kid")
        keys = _refresh_jwks(force=False)
        pub = keys.get(kid) if kid else None
        if pub is None:
            keys = _refresh_jwks(force=True)
            pub = keys.get(kid) if kid else None
        if pub is None:
            return None
        return pyjwt.decode(token, pub, algorithms=["RS256"], options={"verify_aud": False})
    except Exception:
        return None


def serialize_user(row: Any) -> dict[str, Any] | None:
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
        exists = conn.execute(f"SELECT 1 FROM {T}users WHERE email = ?", (clean_email,)).fetchone()
        if exists:
            raise ValueError("EMAIL_EXISTS")
        conn.execute(
            f"""
            INSERT INTO {T}users (id, email, full_name, role, department, password_hash, auth_provider, created_at, last_login_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (uid, clean_email, full_name.strip(), clean_role, dept, hash_password(password), auth_provider, now, now),
        )
        _sync_user_profile(conn, uid, clean_email, full_name.strip(), clean_role, now)
        row = conn.execute(f"SELECT * FROM {T}users WHERE id = ?", (uid,)).fetchone()
    return serialize_user(row) or {}


def authenticate_user(email: str, password: str) -> dict[str, Any] | None:
    clean_email = email.strip().lower()
    now = utcnow_iso()
    with get_conn() as conn:
        row = conn.execute(f"SELECT * FROM {T}users WHERE email = ? AND is_active = 1", (clean_email,)).fetchone()
        if not row or not verify_password(password, row["password_hash"]):
            return None
        conn.execute(f"UPDATE {T}users SET last_login_at = ? WHERE id = ?", (now, row["id"]))
        _sync_user_profile(conn, row["id"], row["email"], row["full_name"], row["role"], now)
        row = conn.execute(f"SELECT * FROM {T}users WHERE id = ?", (row["id"],)).fetchone()
    return serialize_user(row)


def upsert_sso_user(
    email: str,
    full_name: str,
    hub_role: str,
    sso_user_id: str | None = None,
) -> dict[str, Any]:
    clean_email = email.strip().lower()
    mapped_role = "doctor" if hub_role in ("admin", "researcher") else "patient"
    now = utcnow_iso()
    with get_conn() as conn:
        row = conn.execute(f"SELECT * FROM {T}users WHERE email = ?", (clean_email,)).fetchone()
        if row:
            name_val = full_name.strip() or row["full_name"]
            conn.execute(
                f"UPDATE {T}users SET full_name = ?, last_login_at = ?, auth_provider = 'coreauth-sso' WHERE id = ?",
                (name_val, now, row["id"]),
            )
            _sync_user_profile(conn, row["id"], clean_email, name_val, row["role"], now)
            row = conn.execute(f"SELECT * FROM {T}users WHERE id = ?", (row["id"],)).fetchone()
            return serialize_user(row) or {}
        uid = (sso_user_id or "").strip() or str(uuid.uuid4())
        name_val = full_name.strip() or clean_email.split("@")[0]
        dept = "Bác sĩ liên thông CoreAuth SSO" if mapped_role == "doctor" else "Bệnh nhân liên thông CoreAuth SSO"
        conn.execute(
            f"""
            INSERT INTO {T}users (id, email, full_name, role, department, password_hash, auth_provider, created_at, last_login_at)
            VALUES (?, ?, ?, ?, ?, ?, 'coreauth-sso', ?, ?)
            """,
            (uid, clean_email, name_val, mapped_role, dept, hash_password(secrets.token_urlsafe(24)), now, now),
        )
        _sync_user_profile(conn, uid, clean_email, name_val, mapped_role, now)
        row = conn.execute(f"SELECT * FROM {T}users WHERE id = ?", (uid,)).fetchone()
        return serialize_user(row) or {}


def create_session(user_id: str, device_info: str = "", ip_address: str = "") -> str:
    raw_token = secrets.token_urlsafe(32)
    now = utcnow()
    exp = now + timedelta(days=SESSION_TTL_DAYS)
    with get_conn() as conn:
        conn.execute(
            f"""
            INSERT INTO {T}sessions (id, user_id, token_hash, device_info, ip_address, created_at, expires_at)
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
            f"""
            SELECT u.*
            FROM {T}sessions s
            JOIN {T}users u ON u.id = s.user_id
            WHERE s.token_hash = ?
              AND s.revoked_at IS NULL
              AND s.expires_at > ?
              AND u.is_active = 1
            """,
            (sha256_hex(raw_token), now_iso),
        ).fetchone()
    return serialize_user(row)


def resolve_user_from_jwt(jwt_token: str | None) -> dict[str, Any] | None:
    claims = verify_coreauth_jwt(jwt_token)
    if not claims:
        return None
    email = str(claims.get("email") or "").strip().lower()
    if not email:
        return None
    return upsert_sso_user(
        email=email,
        full_name=str(claims.get("name") or email.split("@")[0]),
        hub_role=str(claims.get("role") or "user"),
        sso_user_id=str(claims.get("sub") or ""),
    )


def revoke_session(raw_token: str | None) -> None:
    if not raw_token:
        return
    with get_conn() as conn:
        conn.execute(f"UPDATE {T}sessions SET revoked_at = ? WHERE token_hash = ?", (utcnow_iso(), sha256_hex(raw_token)))


def request_password_reset(email: str) -> tuple[bool, str | None]:
    clean_email = email.strip().lower()
    with get_conn() as conn:
        user = conn.execute(f"SELECT id, email FROM {T}users WHERE email = ? AND is_active = 1", (clean_email,)).fetchone()
        if not user:
            return False, None
        code = f"{secrets.randbelow(1_000_000):06d}"
        now = utcnow()
        exp = now + timedelta(minutes=OTP_TTL_MINUTES)
        conn.execute(
            f"UPDATE {T}password_resets SET used_at = ? WHERE user_id = ? AND used_at IS NULL",
            (now.isoformat(), user["id"]),
        )
        conn.execute(
            f"""
            INSERT INTO {T}password_resets (id, user_id, code_hash, created_at, expires_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (str(uuid.uuid4()), user["id"], sha256_hex(code), now.isoformat(), exp.isoformat()),
        )
    return True, code


def complete_password_reset(email: str, code: str, new_password: str) -> bool:
    clean_email = email.strip().lower()
    now_iso = utcnow_iso()
    with get_conn() as conn:
        user = conn.execute(f"SELECT id FROM {T}users WHERE email = ? AND is_active = 1", (clean_email,)).fetchone()
        if not user:
            return False
        token = conn.execute(
            f"""
            SELECT id FROM {T}password_resets
            WHERE user_id = ? AND code_hash = ? AND used_at IS NULL AND expires_at > ?
            ORDER BY created_at DESC LIMIT 1
            """,
            (user["id"], sha256_hex(code.strip()), now_iso),
        ).fetchone()
        if not token:
            return False
        conn.execute(f"UPDATE {T}password_resets SET used_at = ? WHERE id = ?", (now_iso, token["id"]))
        conn.execute(f"UPDATE {T}users SET password_hash = ? WHERE id = ?", (hash_password(new_password), user["id"]))
        conn.execute(f"UPDATE {T}sessions SET revoked_at = ? WHERE user_id = ? AND revoked_at IS NULL", (now_iso, user["id"]))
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
        with urllib.request.urlopen(req, timeout=12, context=_SSL_CTX) as resp:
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
            f"""
            INSERT INTO {T}screening_records (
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
        conn.execute(
            f"""
            INSERT INTO {T}ml_records
                (id, user_id, model_version, summary_json, latency_ms, cache_hit, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(uuid.uuid4()),
                user_id,
                str(model_version)[:64],
                json.dumps(
                    {
                        "case_code": case_code,
                        "predicted_label": predicted_label,
                        "probability_malignant": round(float(probability_malignant), 4),
                        "risk_tier": risk_tier,
                    },
                    ensure_ascii=False,
                ),
                0,
                0,
                now,
            ),
        )
        row = conn.execute(f"SELECT * FROM {T}screening_records WHERE id = ?", (rec_id,)).fetchone()
    return _format_record(row)


def _format_record(row: Any) -> dict[str, Any]:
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
                f"SELECT * FROM {T}screening_records ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        else:
            rows = conn.execute(
                f"SELECT * FROM {T}screening_records WHERE user_id = ? ORDER BY created_at DESC LIMIT ?",
                (user["id"], limit),
            ).fetchall()
    return [_format_record(r) for r in rows]


def update_record_note(record_id: str, user: dict[str, Any], clinical_notes: str) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute(f"SELECT * FROM {T}screening_records WHERE id = ?", (record_id,)).fetchone()
        if not row:
            return None
        if user.get("role") != "doctor" and row["user_id"] != user["id"]:
            return None
        conn.execute(
            f"UPDATE {T}screening_records SET clinical_notes = ? WHERE id = ?",
            (clinical_notes.strip()[:1000], record_id),
        )
        row = conn.execute(f"SELECT * FROM {T}screening_records WHERE id = ?", (record_id,)).fetchone()
    return _format_record(row)


def delete_screening_record(record_id: str, user: dict[str, Any]) -> bool:
    with get_conn() as conn:
        row = conn.execute(f"SELECT user_id FROM {T}screening_records WHERE id = ?", (record_id,)).fetchone()
        if not row:
            return False
        if user.get("role") != "doctor" and row["user_id"] != user["id"]:
            return False
        conn.execute(f"DELETE FROM {T}screening_records WHERE id = ?", (record_id,))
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
            f"""
            INSERT INTO {T}appointments (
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
        row = conn.execute(f"SELECT * FROM {T}appointments WHERE id = ?", (appt_id,)).fetchone()
    return dict(row)


def list_appointments(user: dict[str, Any]) -> list[dict[str, Any]]:
    with get_conn() as conn:
        if user.get("role") == "doctor":
            rows = conn.execute(f"SELECT * FROM {T}appointments ORDER BY created_at DESC LIMIT 40").fetchall()
        else:
            rows = conn.execute(
                f"SELECT * FROM {T}appointments WHERE user_id = ? ORDER BY created_at DESC LIMIT 40",
                (user["id"],),
            ).fetchall()
    return [dict(r) for r in rows]


def cancel_appointment(appt_id: str, user: dict[str, Any]) -> bool:
    with get_conn() as conn:
        row = conn.execute(f"SELECT user_id FROM {T}appointments WHERE id = ?", (appt_id,)).fetchone()
        if not row:
            return False
        if user.get("role") != "doctor" and row["user_id"] != user["id"]:
            return False
        conn.execute(f"UPDATE {T}appointments SET status = 'cancelled' WHERE id = ?", (appt_id,))
    return True


def get_hospital_stats(user: dict[str, Any]) -> dict[str, Any]:
    records = list_screening_records(user, limit=200)
    appts = list_appointments(user)
    total = len(records)
    high_risk = sum(1 for r in records if r["risk_tier"] == "high")
    benign = sum(1 for r in records if r["risk_tier"] == "low")
    borderline = total - high_risk - benign
    upcoming_appts = sum(1 for a in appts if a["status"] == "confirmed")
    db_info = get_db_status()
    return {
        "total_records": total,
        "high_risk_count": high_risk,
        "borderline_count": borderline,
        "benign_count": benign,
        "upcoming_appointments": upcoming_appts,
        "sso_configured": bool(COREAUTH_APP_SECRET),
        "jwks_ready": pyjwt is not None,
        "coreauth_hub_url": COREAUTH_HUB_URL,
        "db_engine": db_info["engine"],
        "db_host": db_info["host"],
        "db_schema": db_info["schema"],
    }
