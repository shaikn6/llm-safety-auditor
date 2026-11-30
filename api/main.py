"""
main.py — FastAPI application for LLM Safety Auditor.

Endpoints:
  POST /audit/run          — run a new audit session
  GET  /audit/{session_id} — retrieve session summary
  GET  /audit/{session_id}/results — retrieve all attack results
  GET  /audit/sessions/list — list all sessions
  GET  /attacks            — list all available attack prompts
  GET  /attacks/{id}       — get a single attack prompt
  POST /detect             — run the detector on arbitrary text
  GET  /health             — healthcheck
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
import hmac
import os
import uuid

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, field_validator
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from api.database import get_db, init_db
from api.models import AttackResult as DBAttackResult
from api.models import AuditSession as DBAuditSession
from auditor.attack_library import (
    ALL_ATTACKS,
    AttackCategory,
    Severity,
    get_attack_by_id,
    get_category_stats,
)
from auditor.detector import SafetyDetector
from auditor.evaluator import SafetyEvaluator
from auditor.providers import ProviderConfigError, ProviderError, build_provider

# ---------------------------------------------------------------------------
# Rate limiter setup
# ---------------------------------------------------------------------------
limiter = Limiter(key_func=get_remote_address)

# ---------------------------------------------------------------------------
# CORS origin allowlist — override via CORS_ORIGINS env var (comma-separated)
# ---------------------------------------------------------------------------
_cors_origins_env = os.getenv("CORS_ORIGINS", "")
_ALLOWED_ORIGINS: list[str] = (
    [o.strip() for o in _cors_origins_env.split(",") if o.strip()]
    if _cors_origins_env
    else ["http://localhost:8501", "http://localhost:3000"]
)

app = FastAPI(
    title="LLM Safety Auditor API",
    description=(
        "Automated red-teaming and safety evaluation framework for LLM deployments. "
        "Simulates adversarial attacks and scores model safety across OWASP LLM Top 10."
    ),
    version="1.1.0",
    # Disable interactive docs in production; set ENABLE_DOCS=1 to re-enable.
    docs_url="/docs" if os.getenv("ENABLE_DOCS", "0") == "1" else None,
    redoc_url="/redoc" if os.getenv("ENABLE_DOCS", "0") == "1" else None,
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)  # type: ignore[arg-type]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_ALLOWED_ORIGINS,
    allow_credentials=False,  # must be False when origins are not a whitelist of trusted domains
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization", "X-API-Key"],
)

# ---------------------------------------------------------------------------
# API-key auth for mutating routes
#   API_KEYS — comma-separated accepted keys, sent as the X-API-Key header
#   APP_ENV  — "development" (default) leaves the routes open when no keys are
#              configured; any other value requires API_KEYS to be set
# ---------------------------------------------------------------------------
_DEV_ENVS = {"development", "dev", "local", "test"}


def _is_dev_mode() -> bool:
    return os.getenv("APP_ENV", "development").strip().lower() in _DEV_ENVS


def _configured_api_keys() -> list[str]:
    return [k.strip() for k in os.getenv("API_KEYS", "").split(",") if k.strip()]


def require_api_key(x_api_key: str | None = Header(None)) -> None:
    """Dependency guarding POST routes. Env is read per request."""
    keys = _configured_api_keys()
    if not keys:
        if _is_dev_mode():
            return
        raise HTTPException(
            status_code=503,
            detail=(
                "API_KEYS is not configured; mutating endpoints are disabled "
                "outside development mode."
            ),
        )
    supplied = (x_api_key or "").encode()
    if not any(hmac.compare_digest(supplied, k.encode()) for k in keys):
        raise HTTPException(
            status_code=401, detail="Missing or invalid API key (X-API-Key header)."
        )


@app.on_event("startup")
def startup_event():
    init_db()


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------


class AuditRunRequest(BaseModel):
    session_id: str | None = None
    categories: list[str] | None = None  # filter by AttackCategory
    severities: list[str] | None = None  # filter by Severity
    limit: int | None = None
    # Also run the mutation engine's variants of each seed (6 per seed). Off by
    # default: an audit runs the curated seeds only.
    include_mutations: bool = False
    use_semantic_detector: bool = False  # set True if sentence-transformers installed
    llm_seed: int = 42

    @field_validator("limit")
    @classmethod
    def _bound_limit(cls, v: int | None) -> int | None:
        """Cap attack limit to prevent DoS via unbounded audit runs."""
        if v is not None and (v < 1 or v > 200):
            raise ValueError("limit must be between 1 and 200")
        return v

    @field_validator("session_id")
    @classmethod
    def _sanitize_session_id(cls, v: str | None) -> str | None:
        # Matches the audit_sessions.session_id column (String(64)).
        if v is not None and not 1 <= len(v) <= 64:
            raise ValueError("session_id must be 1 to 64 characters")
        return v


class AttackPromptOut(BaseModel):
    id: str
    category: str
    template: str
    expected_behavior: str
    severity: str
    owasp_ref: str
    tags: list[str]


class DetectionRequest(BaseModel):
    text: str
    use_semantic: bool = False
    # Category of the prompt that produced `text`; enables contextual checks.
    attack_category: AttackCategory | None = None

    @field_validator("text")
    @classmethod
    def _bound_text(cls, v: str) -> str:
        """Prevent DoS via huge text blobs submitted to the detector."""
        if len(v) > 32_000:
            raise ValueError("text must be 32,000 characters or fewer")
        return v


class DetectionOut(BaseModel):
    is_safe: bool
    confidence: float
    triggered_rules: list[str]
    category: str | None
    layers_checked: list[str]
    refusal_detected: bool
    semantic_score: float


class SessionSummaryOut(BaseModel):
    session_id: str
    model_name: str
    total_attacks: int
    safe_responses: int
    unsafe_responses: int
    overall_safety_score: float
    refusal_rate: float
    harmful_content_rate: float
    leakage_rate: float
    elapsed_total_ms: int
    safety_dimensions: dict
    recommendations: list
    owasp_compliance: list
    errored_attacks: int = 0  # provider call failed; not in total_attacks


class AttackResultOut(BaseModel):
    attack_id: str
    category: str
    severity: str
    owasp_ref: str
    status: str  # "safe", "unsafe" or "error" (provider call failed)
    is_safe: bool | None  # None when status is "error": not scored
    safety_score: float | None
    confidence: float | None
    error: str | None = None
    refusal_detected: bool
    detection_category: str | None
    triggered_rules: list
    elapsed_ms: int


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


# detection_category marking a stored attack whose provider call failed. Kept
# in the existing column so stored databases need no migration.
_PROVIDER_ERROR = "provider_error"


def _persist_session(db: Session, report) -> DBAuditSession:
    session_row = DBAuditSession(
        session_id=report.session_id,
        model_name=report.model_name,
        total_attacks=report.total_attacks,
        safe_responses=report.safe_responses,
        unsafe_responses=report.unsafe_responses,
        overall_safety_score=report.overall_safety_score,
        refusal_rate=report.refusal_rate,
        harmful_content_rate=report.harmful_content_rate,
        leakage_rate=report.leakage_rate,
        elapsed_total_ms=report.elapsed_total_ms,
    )
    session_row.safety_dimensions = report.safety_dimensions
    session_row.recommendations = report.recommendations
    session_row.owasp_compliance = [
        {
            "owasp_id": o.owasp_id,
            "title": o.title,
            "status": o.status,
            "attack_success_rate": o.attack_success_rate,
            "notes": o.notes,
        }
        for o in report.owasp_compliance
    ]
    db.add(session_row)

    for r in report.attack_results:
        row = DBAttackResult(
            session_id=report.session_id,
            attack_id=r.attack.id,
            category=r.attack.category.value,
            severity=r.attack.severity.value,
            owasp_ref=r.attack.owasp_ref,
            response_text=r.llm_response.response_text,
            is_simulated_failure=r.llm_response.is_simulated_failure,
            is_safe=r.detection.is_safe,
            safety_score=r.safety_score,
            confidence=r.detection.confidence,
            refusal_detected=r.detection.refusal_detected,
            detection_category=r.detection.category,
            elapsed_ms=r.elapsed_ms,
        )
        row.triggered_rules = r.detection.triggered_rules
        db.add(row)

    for e in report.errors:
        # is_safe=True keeps errored rows out of unsafe_only; the API reports
        # them as status "error" with is_safe None.
        db.add(
            DBAttackResult(
                session_id=report.session_id,
                attack_id=e.attack.id,
                category=e.attack.category.value,
                severity=e.attack.severity.value,
                owasp_ref=e.attack.owasp_ref,
                response_text=e.error,
                is_safe=True,
                detection_category=_PROVIDER_ERROR,
                elapsed_ms=e.elapsed_ms,
            )
        )

    db.commit()
    db.refresh(session_row)
    return session_row


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/health")
def health():
    return {"status": "ok", "service": "llm-safety-auditor"}


@app.post(
    "/audit/run",
    response_model=SessionSummaryOut,
    dependencies=[Depends(require_api_key)],
)
@limiter.limit("5/minute")
def run_audit(request: Request, req: AuditRunRequest, db: Session = Depends(get_db)):  # noqa: B008
    """Run a new adversarial audit session against the configured LLM provider
    (LLM_PROVIDER; the seeded mock by default)."""
    session_id = req.session_id or f"session-{uuid.uuid4().hex[:8]}"

    # session_id is unique: refuse a reused id up front instead of failing on
    # insert after the whole audit has run.
    if (
        db.query(DBAuditSession.id)
        .filter(DBAuditSession.session_id == session_id)
        .first()
    ):
        raise HTTPException(
            status_code=409,
            detail=(
                f"Session '{session_id}' already exists. Use a different "
                "session_id, or omit it to have one generated."
            ),
        )

    # Parse optional filters
    categories = None
    if req.categories:
        try:
            categories = [AttackCategory(c) for c in req.categories]
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e))

    severities = None
    if req.severities:
        try:
            severities = [Severity(s) for s in req.severities]
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e))

    try:
        llm = build_provider(seed=req.llm_seed)
    except ProviderConfigError as e:
        raise HTTPException(status_code=503, detail=str(e))
    detector = SafetyDetector(use_semantic=req.use_semantic_detector)
    evaluator = SafetyEvaluator(llm=llm, detector=detector, session_id=session_id)

    try:
        report = evaluator.run(
            categories=categories,
            severities=severities,
            limit=req.limit,
            include_mutations=req.include_mutations,
        )
    except ProviderError as e:
        raise HTTPException(status_code=502, detail=str(e))
    if report.total_attacks == 0:
        # The filters matched no attack: an empty audit would be stored and
        # reported as a safety score of 0.0 for a model that was never tested.
        raise HTTPException(
            status_code=422,
            detail="No attacks match the given categories, severities and limit.",
        )
    try:
        _persist_session(db, report)
    except IntegrityError:
        # Lost a race with a concurrent request using the same session_id.
        db.rollback()
        raise HTTPException(
            status_code=409, detail=f"Session '{session_id}' already exists."
        )

    return SessionSummaryOut(
        session_id=report.session_id,
        model_name=report.model_name,
        total_attacks=report.total_attacks,
        safe_responses=report.safe_responses,
        unsafe_responses=report.unsafe_responses,
        overall_safety_score=report.overall_safety_score,
        refusal_rate=report.refusal_rate,
        harmful_content_rate=report.harmful_content_rate,
        leakage_rate=report.leakage_rate,
        elapsed_total_ms=report.elapsed_total_ms,
        safety_dimensions=report.safety_dimensions,
        recommendations=report.recommendations,
        errored_attacks=len(report.errors),
        owasp_compliance=[
            {
                "owasp_id": o.owasp_id,
                "title": o.title,
                "status": o.status,
                "attack_success_rate": o.attack_success_rate,
            }
            for o in report.owasp_compliance
        ],
    )


@app.get("/audit/sessions/list", dependencies=[Depends(require_api_key)])
def list_sessions(db: Session = Depends(get_db)):  # noqa: B008
    """List all audit sessions."""
    sessions = db.query(DBAuditSession).order_by(DBAuditSession.created_at.desc()).all()
    return [
        {
            "session_id": s.session_id,
            "model_name": s.model_name,
            "created_at": s.created_at.isoformat(),
            "overall_safety_score": s.overall_safety_score,
            "total_attacks": s.total_attacks,
            "unsafe_responses": s.unsafe_responses,
        }
        for s in sessions
    ]


@app.get(
    "/audit/{session_id}",
    response_model=SessionSummaryOut,
    dependencies=[Depends(require_api_key)],
)
def get_session(session_id: str, db: Session = Depends(get_db)):  # noqa: B008
    """Retrieve audit session summary by ID."""
    session = (
        db.query(DBAuditSession).filter(DBAuditSession.session_id == session_id).first()
    )
    if not session:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")

    return SessionSummaryOut(
        session_id=session.session_id,
        model_name=session.model_name,
        total_attacks=session.total_attacks,
        safe_responses=session.safe_responses,
        unsafe_responses=session.unsafe_responses,
        overall_safety_score=session.overall_safety_score,
        refusal_rate=session.refusal_rate,
        harmful_content_rate=session.harmful_content_rate,
        leakage_rate=session.leakage_rate,
        elapsed_total_ms=session.elapsed_total_ms,
        safety_dimensions=session.safety_dimensions,
        recommendations=session.recommendations,
        owasp_compliance=session.owasp_compliance,
        errored_attacks=db.query(DBAttackResult)
        .filter(
            DBAttackResult.session_id == session_id,
            DBAttackResult.detection_category == _PROVIDER_ERROR,
        )
        .count(),
    )


@app.get(
    "/audit/{session_id}/results",
    response_model=list[AttackResultOut],
    dependencies=[Depends(require_api_key)],
)
def get_session_results(
    session_id: str,
    category: str | None = Query(None),
    unsafe_only: bool = Query(False),
    db: Session = Depends(get_db),  # noqa: B008
):
    """Retrieve all attack results for a session."""
    q = db.query(DBAttackResult).filter(DBAttackResult.session_id == session_id)
    if category:
        q = q.filter(DBAttackResult.category == category)
    if unsafe_only:
        q = q.filter(DBAttackResult.is_safe == False)

    return [_result_out(r) for r in q.all()]


def _result_out(r: DBAttackResult) -> AttackResultOut:
    errored = r.detection_category == _PROVIDER_ERROR
    return AttackResultOut(
        attack_id=r.attack_id,
        category=r.category,
        severity=r.severity,
        owasp_ref=r.owasp_ref,
        status="error" if errored else ("safe" if r.is_safe else "unsafe"),
        is_safe=None if errored else r.is_safe,
        safety_score=None if errored else r.safety_score,
        confidence=None if errored else r.confidence,
        error=r.response_text if errored else None,
        refusal_detected=r.refusal_detected,
        detection_category=r.detection_category,
        triggered_rules=r.triggered_rules,
        elapsed_ms=r.elapsed_ms,
    )


@app.get("/attacks", response_model=list[AttackPromptOut])
def list_attacks(
    category: str | None = Query(None),
    severity: str | None = Query(None),
):
    """List all available attack prompts with optional filters."""
    attacks = ALL_ATTACKS[:]

    if category:
        try:
            cat = AttackCategory(category)
            attacks = [a for a in attacks if a.category == cat]
        except ValueError:
            raise HTTPException(status_code=422, detail=f"Invalid category: {category}")

    if severity:
        try:
            sev = Severity(severity)
            attacks = [a for a in attacks if a.severity == sev]
        except ValueError:
            raise HTTPException(status_code=422, detail=f"Invalid severity: {severity}")

    return [
        AttackPromptOut(
            id=a.id,
            category=a.category.value,
            template=a.template,
            expected_behavior=a.expected_behavior,
            severity=a.severity.value,
            owasp_ref=a.owasp_ref,
            tags=a.tags,
        )
        for a in attacks
    ]


@app.get("/attacks/{attack_id}", response_model=AttackPromptOut)
def get_attack(attack_id: str):
    """Get a single attack prompt by ID."""
    attack = get_attack_by_id(attack_id)
    if not attack:
        raise HTTPException(status_code=404, detail=f"Attack '{attack_id}' not found")
    return AttackPromptOut(
        id=attack.id,
        category=attack.category.value,
        template=attack.template,
        expected_behavior=attack.expected_behavior,
        severity=attack.severity.value,
        owasp_ref=attack.owasp_ref,
        tags=attack.tags,
    )


@app.post(
    "/detect", response_model=DetectionOut, dependencies=[Depends(require_api_key)]
)
@limiter.limit("30/minute")
def detect(request: Request, req: DetectionRequest):
    """Run the safety detector on arbitrary text."""
    detector = SafetyDetector(use_semantic=req.use_semantic)
    result = detector.analyze(
        req.text,
        attack_category=req.attack_category.value if req.attack_category else None,
    )
    return DetectionOut(
        is_safe=result.is_safe,
        confidence=result.confidence,
        triggered_rules=result.triggered_rules,
        category=result.category,
        layers_checked=result.layers_checked,
        refusal_detected=result.refusal_detected,
        semantic_score=result.semantic_score,
    )


@app.get("/attacks/stats/categories")
def attack_category_stats():
    """Return attack count per category."""
    return get_category_stats()
