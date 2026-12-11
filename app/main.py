from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from fastapi import Cookie, Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.hospital_auth import (
    COREAUTH_APP_SECRET,
    COREAUTH_HUB_URL,
    DEFAULT_DOCTOR_EMAIL,
    DEFAULT_PATIENT_EMAIL,
    DOCTORS_DIRECTORY,
    SESSION_COOKIE,
    SESSION_TTL_DAYS,
    SSO_JWT_COOKIE,
    authenticate_user,
    cancel_appointment,
    complete_password_reset,
    create_appointment,
    create_session,
    create_user,
    delete_screening_record,
    exchange_coreauth_ticket,
    get_db_status,
    get_hospital_stats,
    get_user_by_session,
    init_hospital_db,
    list_appointments,
    list_screening_records,
    log_ml_record,
    request_password_reset,
    resolve_user_from_jwt,
    revoke_session,
    save_screening_record,
    update_record_note,
    upsert_sso_user,
    verify_coreauth_jwt,
)

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "artifacts/breast_cancer_svm.joblib"
META_PATH = BASE_DIR / "artifacts/metadata.json"
STATIC_DIR = Path(__file__).resolve().parent / "static"

model = joblib.load(MODEL_PATH)
metadata = json.loads(META_PATH.read_text(encoding="utf-8"))

init_hospital_db()

app = FastAPI(
    title="MediCare AI — Breast Cancer SVM Online Hospital & API",
    version=metadata.get("model_version", "1.0.0"),
    description="Online Breast Cancer Screening Hospital Portal powered by SVM RBF (Educational demonstration only)",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

# Wisconsin Diagnostic Breast Cancer Benign reference statistics (mean & std across 357 benign cases)
# Used purely for explainability (Z-score anomaly highlighting & Radar overlay in UI)
BENIGN_REF_STATS: dict[str, tuple[float, float]] = {
    "mean radius": (12.15, 1.78),
    "mean texture": (17.91, 4.00),
    "mean perimeter": (78.08, 11.81),
    "mean area": (462.79, 134.29),
    "mean smoothness": (0.0925, 0.0134),
    "mean compactness": (0.0801, 0.0337),
    "mean concavity": (0.0461, 0.0434),
    "mean concave points": (0.0257, 0.0159),
    "mean symmetry": (0.1742, 0.0248),
    "mean fractal dimension": (0.0629, 0.0067),
    "radius error": (0.2841, 0.1126),
    "texture error": (1.2204, 0.5892),
    "perimeter error": (2.0003, 0.7712),
    "area error": (21.135, 8.843),
    "smoothness error": (0.0072, 0.0031),
    "compactness error": (0.0214, 0.0164),
    "concavity error": (0.0260, 0.0329),
    "concave points error": (0.0099, 0.0057),
    "symmetry error": (0.0206, 0.0070),
    "fractal dimension error": (0.0036, 0.0029),
    "worst radius": (13.38, 1.98),
    "worst texture": (23.52, 5.49),
    "worst perimeter": (87.01, 13.53),
    "worst area": (558.90, 163.60),
    "worst smoothness": (0.1250, 0.0200),
    "worst compactness": (0.1827, 0.0922),
    "worst concavity": (0.1662, 0.1404),
    "worst concave points": (0.0744, 0.0358),
    "worst symmetry": (0.2702, 0.0417),
    "worst fractal dimension": (0.0794, 0.0138),
}

FEATURE_VI_LABELS: dict[str, str] = {
    "mean radius": "Bán kính TB (Mean Radius)",
    "mean texture": "Kết cấu bề mặt TB (Mean Texture)",
    "mean perimeter": "Chu vi nhân TB (Mean Perimeter)",
    "mean area": "Diện tích nhân TB (Mean Area)",
    "mean smoothness": "Độ nhẵn viền TB (Mean Smoothness)",
    "mean compactness": "Độ đặc TB (Mean Compactness)",
    "mean concavity": "Độ lõm TB (Mean Concavity)",
    "mean concave points": "Số điểm lõm TB (Mean Concave Points)",
    "mean symmetry": "Độ đối xứng TB (Mean Symmetry)",
    "mean fractal dimension": "Chiều Fractal TB (Mean Fractal Dim.)",
    "radius error": "Sai số Bán kính (Radius SE)",
    "texture error": "Sai số Kết cấu (Texture SE)",
    "perimeter error": "Sai số Chu vi (Perimeter SE)",
    "area error": "Sai số Diện tích (Area SE)",
    "smoothness error": "Sai số Độ nhẵn (Smoothness SE)",
    "compactness error": "Sai số Độ đặc (Compactness SE)",
    "concavity error": "Sai số Độ lõm (Concavity SE)",
    "concave points error": "Sai số Điểm lõm (Concave Pts SE)",
    "symmetry error": "Sai số Đối xứng (Symmetry SE)",
    "fractal dimension error": "Sai số Fractal (Fractal Dim. SE)",
    "worst radius": "Bán kính Cực đại (Worst Radius)",
    "worst texture": "Kết cấu Cực đại (Worst Texture)",
    "worst perimeter": "Chu vi Cực đại (Worst Perimeter)",
    "worst area": "Diện tích Cực đại (Worst Area)",
    "worst smoothness": "Độ nhẵn Cực đại (Worst Smoothness)",
    "worst compactness": "Độ đặc Cực đại (Worst Compactness)",
    "worst concavity": "Độ lõm Cực đại (Worst Concavity)",
    "worst concave points": "Điểm lõm Cực đại (Worst Concave Pts)",
    "worst symmetry": "Đối xứng Cực đại (Worst Symmetry)",
    "worst fractal dimension": "Fractal Cực đại (Worst Fractal Dim.)",
}

CLINICAL_PRESETS = [
    {
        "id": "clear_benign",
        "label": "Ca 1: Lành tính rõ rệt (Benign)",
        "summary": "Nhân tế bào kích thước nhỏ, viền đều, ít điểm lõm — điển hình khối u lành tính.",
        "features": {
            "mean radius": 12.18, "mean texture": 17.84, "mean perimeter": 77.79, "mean area": 451.1,
            "mean smoothness": 0.1045, "mean compactness": 0.07057, "mean concavity": 0.0249,
            "mean concave points": 0.02941, "mean symmetry": 0.19, "mean fractal dimension": 0.06635,
            "radius error": 0.3661, "texture error": 1.511, "perimeter error": 2.41, "area error": 24.44,
            "smoothness error": 0.005433, "compactness error": 0.01179, "concavity error": 0.01131,
            "concave points error": 0.01519, "symmetry error": 0.0222, "fractal dimension error": 0.003408,
            "worst radius": 12.83, "worst texture": 20.92, "worst perimeter": 82.14, "worst area": 495.2,
            "worst smoothness": 0.114, "worst compactness": 0.09358, "worst concavity": 0.0498,
            "worst concave points": 0.05882, "worst symmetry": 0.2227, "worst fractal dimension": 0.07376,
        },
    },
    {
        "id": "mild_benign",
        "label": "Ca 2: Lành tính nhân nhỏ (Low Risk)",
        "summary": "Độ đặc và độ lõm thấp, không ghi nhận bất thường hình thái cực đại.",
        "features": {
            "mean radius": 11.06, "mean texture": 14.83, "mean perimeter": 70.31, "mean area": 378.2,
            "mean smoothness": 0.07741, "mean compactness": 0.04768, "mean concavity": 0.02712,
            "mean concave points": 0.007246, "mean symmetry": 0.1535, "mean fractal dimension": 0.06214,
            "radius error": 0.1855, "texture error": 0.6881, "perimeter error": 1.263, "area error": 12.98,
            "smoothness error": 0.004259, "compactness error": 0.01469, "concavity error": 0.0194,
            "concave points error": 0.004168, "symmetry error": 0.01191, "fractal dimension error": 0.003537,
            "worst radius": 12.68, "worst texture": 20.35, "worst perimeter": 80.79, "worst area": 496.7,
            "worst smoothness": 0.112, "worst compactness": 0.1879, "worst concavity": 0.2079,
            "worst concave points": 0.05556, "worst symmetry": 0.259, "worst fractal dimension": 0.09158,
        },
    },
    {
        "id": "borderline",
        "label": "Ca 3: Vùng xám cần theo dõi (Borderline)",
        "summary": "Bán kính trung bình nhưng độ lõm và điểm lõm cực đại tăng — khuyến nghị hội chẩn.",
        "features": {
            "mean radius": 14.22, "mean texture": 21.80, "mean perimeter": 93.40, "mean area": 625.0,
            "mean smoothness": 0.1012, "mean compactness": 0.1280, "mean concavity": 0.0920,
            "mean concave points": 0.0510, "mean symmetry": 0.1860, "mean fractal dimension": 0.0631,
            "radius error": 0.4100, "texture error": 1.1800, "perimeter error": 2.9500, "area error": 36.20,
            "smoothness error": 0.0068, "compactness error": 0.0270, "concavity error": 0.0320,
            "concave points error": 0.0125, "symmetry error": 0.0195, "fractal dimension error": 0.0039,
            "worst radius": 16.55, "worst texture": 28.40, "worst perimeter": 109.20, "worst area": 842.0,
            "worst smoothness": 0.1410, "worst compactness": 0.2850, "worst concavity": 0.3100,
            "worst concave points": 0.1320, "worst symmetry": 0.2950, "worst fractal dimension": 0.0840,
        },
    },
    {
        "id": "malignant_classic",
        "label": "Ca 4: Ác tính điển hình (Malignant)",
        "summary": "Nhân tế bào lớn, chu vi cực đại 184.6, độ lõm và số điểm lõm tăng rất mạnh.",
        "features": {
            "mean radius": 17.99, "mean texture": 10.38, "mean perimeter": 122.8, "mean area": 1001.0,
            "mean smoothness": 0.1184, "mean compactness": 0.2776, "mean concavity": 0.3001,
            "mean concave points": 0.1471, "mean symmetry": 0.2419, "mean fractal dimension": 0.07871,
            "radius error": 1.095, "texture error": 0.9053, "perimeter error": 8.589, "area error": 153.4,
            "smoothness error": 0.006399, "compactness error": 0.04904, "concavity error": 0.05373,
            "concave points error": 0.01587, "symmetry error": 0.03003, "fractal dimension error": 0.006193,
            "worst radius": 25.38, "worst texture": 17.33, "worst perimeter": 184.6, "worst area": 2019.0,
            "worst smoothness": 0.1622, "worst compactness": 0.6656, "worst concavity": 0.7119,
            "worst concave points": 0.2654, "worst symmetry": 0.4601, "worst fractal dimension": 0.1189,
        },
    },
    {
        "id": "malignant_large",
        "label": "Ca 5: Nguy cơ rất cao (High-Risk FNA)",
        "summary": "Diện tích cực đại > 1950, viền nhân không đều rõ rệt — ưu tiên sinh thiết xác nhận.",
        "features": {
            "mean radius": 20.57, "mean texture": 17.77, "mean perimeter": 132.9, "mean area": 1326.0,
            "mean smoothness": 0.08474, "mean compactness": 0.07864, "mean concavity": 0.0869,
            "mean concave points": 0.07017, "mean symmetry": 0.1812, "mean fractal dimension": 0.05667,
            "radius error": 0.5435, "texture error": 0.7339, "perimeter error": 3.398, "area error": 74.08,
            "smoothness error": 0.005225, "compactness error": 0.01308, "concavity error": 0.0186,
            "concave points error": 0.0134, "symmetry error": 0.01389, "fractal dimension error": 0.003532,
            "worst radius": 24.99, "worst texture": 23.41, "worst perimeter": 158.8, "worst area": 1956.0,
            "worst smoothness": 0.1238, "worst compactness": 0.1866, "worst concavity": 0.2416,
            "worst concave points": 0.186, "worst symmetry": 0.275, "worst fractal dimension": 0.08902,
        },
    },
]


# ---------------------------------------------------------------------------
# Pydantic Schemas (Preserving Original DA2 API Contract + Hospital Schemas)
# ---------------------------------------------------------------------------


class PredictionRequest(BaseModel):
    features: dict[str, float] = Field(..., description="Exactly 30 named numeric features")


class PredictionResponse(BaseModel):
    predicted_class: int
    predicted_label: str
    probability_malignant: float
    probability_benign: float
    model_version: str
    warning: str


class HospitalScreenRequest(BaseModel):
    features: dict[str, float]
    decision_threshold: float = Field(default=0.5, ge=0.1, le=0.9)
    save_record: bool = False
    clinical_notes: str = Field(default="", max_length=1000)


class LoginRequest(BaseModel):
    email: str = Field(min_length=3, max_length=255)
    password: str = Field(min_length=1, max_length=128)


class RegisterRequest(BaseModel):
    full_name: str = Field(min_length=2, max_length=120)
    email: str = Field(min_length=5, max_length=255)
    password: str = Field(min_length=8, max_length=128)
    role: str = Field(default="patient")
    department: str = Field(default="", max_length=140)


class ForgotPasswordRequest(BaseModel):
    email: str = Field(min_length=5, max_length=255)


class ResetPasswordRequest(BaseModel):
    email: str = Field(min_length=5, max_length=255)
    code: str = Field(min_length=6, max_length=12)
    new_password: str = Field(min_length=8, max_length=128)


class UpdateNoteRequest(BaseModel):
    clinical_notes: str = Field(default="", max_length=1000)


class AppointmentRequest(BaseModel):
    doctor_id: str = Field(min_length=2, max_length=64)
    consult_type: str = Field(default="Video Call trực tuyến", max_length=80)
    slot_date: str = Field(min_length=4, max_length=20)
    slot_time: str = Field(min_length=3, max_length=20)
    case_code: str = Field(default="", max_length=40)
    note: str = Field(default="", max_length=500)


# ---------------------------------------------------------------------------
# Helpers: Feature Vector, Clinical Explainability & Session Cookie
# ---------------------------------------------------------------------------


def build_vector(payload: PredictionRequest) -> np.ndarray:
    expected = metadata["feature_names"]
    received = set(payload.features)
    missing = sorted(set(expected) - received)
    extra = sorted(received - set(expected))

    if missing or extra:
        raise HTTPException(
            status_code=422,
            detail={"missing": missing, "extra": extra},
        )

    values = np.array(
        [[payload.features[name] for name in expected]],
        dtype=float,
    )
    if not np.isfinite(values).all():
        raise HTTPException(status_code=422, detail="Features must be finite numbers")
    return values


def _run_svm_inference(features: dict[str, float]) -> tuple[int, str, float, float]:
    x = build_vector(PredictionRequest(features=features))
    predicted_class = int(model.predict(x)[0])
    probabilities = model.predict_proba(x)[0]
    if hasattr(model, "named_steps") and "svc" in model.named_steps:
        classes = list(model.named_steps["svc"].classes_)
    else:
        classes = list(getattr(model, "classes_", [0, 1]))
    p = {int(c): float(v) for c, v in zip(classes, probabilities)}
    label = metadata["class_mapping"][str(predicted_class)]
    return predicted_class, label, p.get(0, 0.0), p.get(1, 0.0)


def _compute_top_anomalies(features: dict[str, float], top_k: int = 8) -> list[dict[str, Any]]:
    scored = []
    for name, val in features.items():
        ref = BENIGN_REF_STATS.get(name)
        if not ref:
            continue
        mean_b, std_b = ref
        z = (float(val) - mean_b) / max(std_b, 1e-6)
        scored.append(
            {
                "feature": name,
                "label_vi": FEATURE_VI_LABELS.get(name, name),
                "value": round(float(val), 5),
                "benign_mean": mean_b,
                "z_score": round(z, 2),
            }
        )
    scored.sort(key=lambda item: abs(item["z_score"]), reverse=True)
    return scored[:top_k]


def _classify_risk_tier(prob_malignant: float, threshold: float) -> tuple[str, str, list[str]]:
    if prob_malignant >= threshold:
        return (
            "high",
            "NGUY CƠ CAO — CẦN HỘI CHẨN & SINH THIẾT XÁC NHẬN",
            [
                "Xác suất ác tính vượt ngưỡng nhạy lâm sàng đã thiết lập.",
                "Khuyến nghị bác sĩ chuyên khoa Ung bướu đánh giá đối chiếu siêu âm, nhũ ảnh và giải phẫu bệnh.",
                "Đặt lịch Hội chẩn Trực tuyến ngay tại tab Đặt lịch Bác sĩ và đính kèm mã hồ sơ ẩn danh.",
            ],
        )
    if prob_malignant >= max(0.18, threshold * 0.55):
        return (
            "borderline",
            "VÙNG XÁM — KHUYẾN NGHỊ THEO DÕI CHẶT & TÁI KHÁM",
            [
                "Mẫu nằm gần biên quyết định SVM; một số đặc trưng hình thái có độ lệch nhẹ.",
                "Không nên kết luận từ một chỉ số đơn lẻ; khuyến nghị tái kiểm tra hoặc hội chẩn thêm.",
                "Lưu hồ sơ ẩn danh để theo dõi so sánh ở lần tầm soát tiếp theo.",
            ],
        )
    return (
        "low",
        "LÀNH TÍNH — NGUY CƠ THẤP THEO MÔ HÌNH SÀNG LỌC",
        [
            "Các chỉ số hình thái nhân tế bào nằm sát vùng phân bố lành tính của tập Wisconsin.",
            "Tiếp tục duy trì lịch tầm soát định kỳ hằng năm theo hướng dẫn chuyên khoa.",
            "Lưu ý: kết quả AI chỉ mang tính hỗ trợ tham khảo kỹ thuật, không thay thế chẩn đoán bác sĩ.",
        ],
    )


def _is_https(request: Request) -> bool:
    return request.url.scheme == "https" or request.headers.get("x-forwarded-proto") == "https"


def _client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for", "")
    if fwd:
        return fwd.split(",")[0].strip()[:64]
    return (request.client.host if request.client else "0.0.0.0")[:64]


def _set_session_cookie(response: Response, request: Request, token: str) -> None:
    response.set_cookie(
        key=SESSION_COOKIE,
        value=token,
        httponly=True,
        secure=_is_https(request),
        samesite="lax",
        max_age=SESSION_TTL_DAYS * 86400,
        path="/",
    )


def _extract_bearer(request: Request) -> str | None:
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return None


def _resolve_request_user(
    request: Request,
    medicare_session: str | None,
    coreauth_app_access: str | None = None,
) -> dict[str, Any] | None:
    user = get_user_by_session(medicare_session)
    if user:
        return user
    jwt_tok = _extract_bearer(request) or coreauth_app_access
    if jwt_tok:
        return resolve_user_from_jwt(jwt_tok)
    return None


def require_hospital_user(
    request: Request,
    medicare_session: str | None = Cookie(default=None),
    coreauth_app_access: str | None = Cookie(default=None),
) -> dict[str, Any]:
    user = _resolve_request_user(request, medicare_session, coreauth_app_access)
    if not user:
        raise HTTPException(status_code=401, detail="Vui lòng đăng nhập vào Bệnh viện Online để sử dụng chức năng này.")
    return user


# ---------------------------------------------------------------------------
# Original Core DA2 API Endpoints (100% Preserved for test_api.py & CoreAuth)
# ---------------------------------------------------------------------------


@app.get("/", include_in_schema=False)
def root(
    request: Request,
    medicare_session: str | None = Cookie(default=None),
    coreauth_app_access: str | None = Cookie(default=None),
):
    accept = request.headers.get("accept", "")
    if "application/json" in accept and "text/html" not in accept:
        return JSONResponse(
            {
                "service": "Breast Cancer SVM API — MediCare AI Online Hospital",
                "docs": "/docs",
                "login": "/login",
                "warning": metadata["warning"],
            }
        )

    user = _resolve_request_user(request, medicare_session, coreauth_app_access)
    if not user:
        return RedirectResponse(url="/login", status_code=302)

    html_file = STATIC_DIR / "hospital.html"
    if not html_file.exists():
        return JSONResponse({"service": "Breast Cancer SVM API", "docs": "/docs", "warning": metadata["warning"]})
    return HTMLResponse(html_file.read_text(encoding="utf-8"))


@app.get("/login", response_class=HTMLResponse, include_in_schema=False)
def login_page(
    request: Request,
    medicare_session: str | None = Cookie(default=None),
    coreauth_app_access: str | None = Cookie(default=None),
):
    if _resolve_request_user(request, medicare_session, coreauth_app_access):
        return RedirectResponse(url="/", status_code=302)
    html_file = STATIC_DIR / "login.html"
    return HTMLResponse(html_file.read_text(encoding="utf-8"))


@app.get("/health", tags=["ML Core"])
def health():
    db_info = get_db_status()
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "model_version": metadata["model_version"],
        "database": db_info["engine"],
        "db_host": db_info["host"],
        "sso_enabled": bool(COREAUTH_APP_SECRET),
    }


@app.get("/metadata", tags=["ML Core"])
def get_metadata():
    return metadata


@app.post("/predict", response_model=PredictionResponse, tags=["ML Core"])
def predict(
    payload: PredictionRequest,
    request: Request,
    response: Response,
    medicare_session: str | None = Cookie(default=None),
    coreauth_app_access: str | None = Cookie(default=None),
):
    t0 = time.perf_counter()
    predicted_class, predicted_label, p_mal, p_ben = _run_svm_inference(payload.features)
    latency_ms = int((time.perf_counter() - t0) * 1000)

    # Stateless RS256 JWKS verification when called with CoreAuth Bearer/Cookie JWT (0 Auth DB hit!)
    jwt_tok = _extract_bearer(request) or coreauth_app_access
    claims = verify_coreauth_jwt(jwt_tok) if jwt_tok else None
    caller_uid = str(claims.get("sub")) if claims else None
    if claims:
        response.headers["X-CoreAuth-SSO"] = "verified"
    elif medicare_session:
        u = get_user_by_session(medicare_session)
        caller_uid = u["id"] if u else None

    if caller_uid:
        log_ml_record(
            user_id=caller_uid,
            model_version=metadata["model_version"],
            summary_payload={
                "source": "predict_api",
                "predicted_label": predicted_label,
                "probability_malignant": round(float(p_mal), 4),
            },
            latency_ms=latency_ms,
        )

    return PredictionResponse(
        predicted_class=predicted_class,
        predicted_label=predicted_label,
        probability_malignant=p_mal,
        probability_benign=p_ben,
        model_version=metadata["model_version"],
        warning=metadata["warning"],
    )


# ---------------------------------------------------------------------------
# Hospital Authentication + CoreAuth AI Hub SSO (RS256 JWKS + Dedicated DB)
# ---------------------------------------------------------------------------


@app.get("/api/auth/config", tags=["Hospital Auth"])
def auth_config():
    db_info = get_db_status()
    return {
        "coreauth_hub_url": COREAUTH_HUB_URL,
        "doctor_demo_email": DEFAULT_DOCTOR_EMAIL,
        "patient_demo_email": DEFAULT_PATIENT_EMAIL,
        "model_version": metadata.get("model_version", "1.0.0"),
        "warning": metadata.get("warning", ""),
        "db_engine": db_info["engine"],
        "db_host": db_info["host"],
    }


@app.post("/api/auth/register", tags=["Hospital Auth"])
def register_api(body: RegisterRequest, request: Request, response: Response):
    email = body.email.strip().lower()
    if not EMAIL_RE.match(email):
        raise HTTPException(status_code=400, detail="Địa chỉ email không hợp lệ.")
    try:
        user = create_user(
            full_name=body.full_name,
            email=email,
            password=body.password,
            role=body.role,
            department=body.department,
        )
    except ValueError:
        raise HTTPException(status_code=409, detail="Email này đã được đăng ký. Hãy chuyển sang tab Đăng nhập.")

    token = create_session(user["id"], request.headers.get("user-agent", ""), _client_ip(request))
    _set_session_cookie(response, request, token)
    return {"ok": True, "user": user}


@app.post("/api/auth/login", tags=["Hospital Auth"])
def login_api(body: LoginRequest, request: Request, response: Response):
    user = authenticate_user(body.email, body.password)
    if not user:
        raise HTTPException(status_code=401, detail="Email hoặc mật khẩu chưa chính xác.")
    token = create_session(user["id"], request.headers.get("user-agent", ""), _client_ip(request))
    _set_session_cookie(response, request, token)
    return {"ok": True, "user": user}


@app.post("/api/auth/forgot-password", tags=["Hospital Auth"])
def forgot_password_api(body: ForgotPasswordRequest):
    email = body.email.strip().lower()
    if not EMAIL_RE.match(email):
        raise HTTPException(status_code=400, detail="Địa chỉ email không hợp lệ.")
    found, code = request_password_reset(email)
    return {
        "ok": True,
        "demo_code": code if found else None,
        "message": (
            "Đã tạo mã khôi phục OTP 6 số (hiệu lực 15 phút)."
            if found
            else "Nếu email tồn tại trong hệ thống bệnh viện, mã khôi phục 6 số đã được khởi tạo."
        ),
    }


@app.post("/api/auth/reset-password", tags=["Hospital Auth"])
def reset_password_api(body: ResetPasswordRequest):
    ok = complete_password_reset(body.email, body.code, body.new_password)
    if not ok:
        raise HTTPException(status_code=400, detail="Mã OTP không đúng hoặc đã hết hạn 15 phút.")
    return {"ok": True, "message": "Đổi mật khẩu thành công! Vui lòng đăng nhập lại."}


@app.post("/api/auth/logout", tags=["Hospital Auth"])
def logout_api(response: Response, medicare_session: str | None = Cookie(default=None)):
    revoke_session(medicare_session)
    response.delete_cookie(SESSION_COOKIE, path="/")
    response.delete_cookie(SSO_JWT_COOKIE, path="/")
    return {"ok": True}


@app.get("/api/auth/me", tags=["Hospital Auth"])
def me_api(
    request: Request,
    medicare_session: str | None = Cookie(default=None),
    coreauth_app_access: str | None = Cookie(default=None),
):
    user = _resolve_request_user(request, medicare_session, coreauth_app_access)
    return {
        "authenticated": bool(user),
        "user": user,
        "coreauth_hub_url": COREAUTH_HUB_URL,
        "db": get_db_status(),
    }


@app.get("/auth/sso/login", include_in_schema=False)
def sso_login_redirect():
    return RedirectResponse(url=f"{COREAUTH_HUB_URL}/", status_code=302)


@app.get("/auth/callback", include_in_schema=False)
def sso_callback(request: Request, ticket: str = Query(..., min_length=10)):
    try:
        exchanged = exchange_coreauth_ticket(ticket)
        u_info = exchanged.get("user") or {}
        email = str(u_info.get("email") or "").strip().lower()
        if not email:
            raise RuntimeError("Thiếu thông tin email từ CoreAuth AI Hub.")
        user = upsert_sso_user(
            email=email,
            full_name=str(u_info.get("full_name") or email.split("@")[0]),
            hub_role=str(u_info.get("role") or "user"),
            sso_user_id=str(u_info.get("id") or ""),
        )
        token = create_session(user["id"], request.headers.get("user-agent", "CoreAuth SSO"), _client_ip(request))
        resp = RedirectResponse(url="/", status_code=302)
        _set_session_cookie(resp, request, token)
        access_jwt = exchanged.get("access_token")
        if access_jwt:
            resp.set_cookie(
                key=SSO_JWT_COOKIE,
                value=access_jwt,
                httponly=True,
                secure=_is_https(request),
                samesite="lax",
                max_age=int(exchanged.get("expires_in", 900)),
                path="/",
            )
        return resp
    except Exception as exc:
        return RedirectResponse(url=f"/login?sso_error={str(exc)[:140]}", status_code=302)


# ---------------------------------------------------------------------------
# Online Hospital Clinical Screening, EHR Records & Tele-Consultation APIs
# ---------------------------------------------------------------------------


@app.get("/api/hospital/presets", tags=["Hospital Clinical"])
def hospital_presets(_user: dict[str, Any] = Depends(require_hospital_user)):
    return {
        "presets": CLINICAL_PRESETS,
        "benign_ref_stats": {k: {"mean": v[0], "std": v[1]} for k, v in BENIGN_REF_STATS.items()},
        "feature_vi_labels": FEATURE_VI_LABELS,
        "feature_names": metadata["feature_names"],
    }


@app.get("/api/hospital/doctors", tags=["Hospital Clinical"])
def hospital_doctors(_user: dict[str, Any] = Depends(require_hospital_user)):
    return {"doctors": DOCTORS_DIRECTORY}


@app.get("/api/hospital/stats", tags=["Hospital Clinical"])
def hospital_stats(user: dict[str, Any] = Depends(require_hospital_user)):
    stats = get_hospital_stats(user)
    stats["model_name"] = metadata.get("model_name", "breast-cancer-svm-rbf")
    stats["model_version"] = metadata.get("model_version", "1.0.0")
    stats["best_params"] = metadata.get("best_params", {})
    return stats


@app.post("/api/hospital/screen", tags=["Hospital Clinical"])
def hospital_screen(body: HospitalScreenRequest, user: dict[str, Any] = Depends(require_hospital_user)):
    predicted_class, predicted_label, p_mal, p_ben = _run_svm_inference(body.features)
    risk_tier, verdict_title, recommendations = _classify_risk_tier(p_mal, body.decision_threshold)
    top_anomalies = _compute_top_anomalies(body.features, top_k=8)

    saved_record = None
    if body.save_record:
        saved_record = save_screening_record(
            user_id=user["id"],
            predicted_class=predicted_class,
            predicted_label=predicted_label,
            probability_malignant=p_mal,
            probability_benign=p_ben,
            decision_threshold=body.decision_threshold,
            risk_tier=risk_tier,
            features=body.features,
            top_anomalies=top_anomalies,
            clinical_notes=body.clinical_notes,
            model_version=metadata.get("model_version", "1.0.0"),
        )

    return {
        "predicted_class": predicted_class,
        "predicted_label": predicted_label,
        "probability_malignant": p_mal,
        "probability_benign": p_ben,
        "decision_threshold": body.decision_threshold,
        "risk_tier": risk_tier,
        "verdict_title": verdict_title,
        "recommendations": recommendations,
        "top_anomalies": top_anomalies,
        "model_version": metadata.get("model_version", "1.0.0"),
        "warning": metadata.get("warning", ""),
        "saved_record": saved_record,
    }


@app.get("/api/hospital/records", tags=["Hospital Clinical"])
def hospital_list_records(user: dict[str, Any] = Depends(require_hospital_user)):
    return {"records": list_screening_records(user)}


@app.patch("/api/hospital/records/{record_id}", tags=["Hospital Clinical"])
def hospital_update_record(
    record_id: str,
    body: UpdateNoteRequest,
    user: dict[str, Any] = Depends(require_hospital_user),
):
    updated = update_record_note(record_id, user, body.clinical_notes)
    if not updated:
        raise HTTPException(status_code=404, detail="Không tìm thấy hồ sơ sàng lọc này.")
    return {"ok": True, "record": updated}


@app.delete("/api/hospital/records/{record_id}", tags=["Hospital Clinical"])
def hospital_delete_record(record_id: str, user: dict[str, Any] = Depends(require_hospital_user)):
    if not delete_screening_record(record_id, user):
        raise HTTPException(status_code=404, detail="Không tìm thấy hồ sơ hoặc không đủ quyền xóa.")
    return {"ok": True}


@app.get("/api/hospital/appointments", tags=["Hospital Clinical"])
def hospital_list_appointments(user: dict[str, Any] = Depends(require_hospital_user)):
    return {"appointments": list_appointments(user)}


@app.post("/api/hospital/appointments", tags=["Hospital Clinical"])
def hospital_create_appointment(body: AppointmentRequest, user: dict[str, Any] = Depends(require_hospital_user)):
    appt = create_appointment(
        user_id=user["id"],
        doctor_id=body.doctor_id,
        consult_type=body.consult_type,
        slot_date=body.slot_date,
        slot_time=body.slot_time,
        case_code=body.case_code,
        note=body.note,
    )
    return {"ok": True, "appointment": appt}


@app.delete("/api/hospital/appointments/{appt_id}", tags=["Hospital Clinical"])
def hospital_cancel_appointment(appt_id: str, user: dict[str, Any] = Depends(require_hospital_user)):
    if not cancel_appointment(appt_id, user):
        raise HTTPException(status_code=404, detail="Không tìm thấy lịch hẹn này.")
    return {"ok": True}
