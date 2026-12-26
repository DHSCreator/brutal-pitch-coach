from __future__ import annotations

import hashlib
import hmac
import os

from twilio.request_validator import RequestValidator  # type: ignore[reportMissingImports]


def skip_signature_check() -> bool:
    return os.getenv("SKIP_TWILIO_SIGNATURE", "false").lower() == "true"


def hash_caller(raw_phone: str) -> str:
    """Превращает номер звонящего в необратимый HMAC-SHA256 хэш для памяти."""
    phone = raw_phone.strip()
    if not phone or phone.lower() == "unknown":
        return ""
    salt = os.getenv("CALLER_HASH_SALT", "").strip() or os.getenv("TWILIO_AUTH_TOKEN", "").strip()
    if not salt:
        if skip_signature_check():
            salt = "dev-local-salt"
        else:
            raise RuntimeError("Set CALLER_HASH_SALT or TWILIO_AUTH_TOKEN in environment.")
    return hmac.new(salt.encode("utf-8"), phone.encode("utf-8"), hashlib.sha256).hexdigest()


def validate_twilio_http(url: str, params: dict[str, str], signature: str) -> bool:
    if skip_signature_check():
        return True
    auth_token = os.getenv("TWILIO_AUTH_TOKEN", "").strip()
    if not auth_token or not signature:
        return False
    validator = RequestValidator(auth_token)
    return bool(validator.validate(url, params, signature))


def validate_twilio_ws(url: str, signature: str) -> bool:
    if skip_signature_check():
        return True
    auth_token = os.getenv("TWILIO_AUTH_TOKEN", "").strip()
    if not auth_token or not signature:
        return False
    validator = RequestValidator(auth_token)
    return bool(validator.validate(url, {}, signature))