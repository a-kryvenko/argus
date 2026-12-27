"""Web Push messages to browsers."""
import base64
import json
import os
import re

import requests
from anyio import CapacityLimiter, to_thread
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from py_vapid import Vapid
from pywebpush import WebPushException, webpush

from dashboard.services.authentication import site_url

TIMEOUT_SECONDS = 10
# Browsers choose the push service. Other addresses are refused, so that an account
# cannot make this server send requests elsewhere.
PUSH_HOSTS = ('fcm.googleapis.com', '.push.services.mozilla.com', '.push.apple.com', '.notify.windows.com')
_SENDERS = CapacityLimiter(4)


class PushUnavailable(Exception):
    pass


class DeviceGone(Exception):
    """The browser no longer accepts messages on this subscription."""


def _encode(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).rstrip(b'=').decode()


def create_private_key() -> str:
    vapid = Vapid()
    vapid.generate_keys()
    return _encode(vapid.private_key.private_numbers().private_value.to_bytes(32))


def public_key() -> str | None:
    """The key browsers subscribe with, or None when push is not configured."""
    private = os.getenv('VAPID_PRIVATE_KEY')
    if not private:
        return None
    return _encode(Vapid.from_string(private).public_key.public_bytes(Encoding.X962, PublicFormat.UncompressedPoint))


def is_push_service(endpoint: str) -> bool:
    # URL parsers disagree about unusual characters before the path, so only plain host names pass.
    match = re.fullmatch(r'https://([a-z0-9.-]+)/[!-~]*', endpoint)
    return match is not None and any(
        match[1] == name or (name.startswith('.') and match[1].endswith(name)) for name in PUSH_HOSTS)


def _send(endpoint: str, p256dh: str, auth: str, payload: dict, ttl: int):
    reply_to = os.getenv('MAIL_REPLY_TO')
    with requests.Session() as session:
        # A redirect could lead to an address outside the push services.
        session.max_redirects = 0
        webpush(
            {'endpoint': endpoint, 'keys': {'p256dh': p256dh, 'auth': auth}}, json.dumps(payload),
            vapid_private_key=os.environ['VAPID_PRIVATE_KEY'],
            # Push services use this address to report problems with the sender.
            vapid_claims={'sub': f'mailto:{reply_to}' if reply_to else site_url()},
            ttl=ttl, timeout=TIMEOUT_SECONDS, headers={'Urgency': 'high'}, requests_session=session,
        )


async def send_push(endpoint: str, p256dh: str, auth: str, payload: dict, *, ttl: int):
    if public_key() is None:
        raise PushUnavailable('Push is not configured')
    try:
        await to_thread.run_sync(_send, endpoint, p256dh, auth, payload, ttl, limiter=_SENDERS)
    except WebPushException as exc:
        status = exc.response.status_code if exc.response is not None else None
        if status in (404, 410):
            raise DeviceGone from None
        raise PushUnavailable(f'HTTP {status}') from None
    except (requests.RequestException, ValueError) as exc:
        # The error text can contain the subscription address, so only its type is kept.
        raise PushUnavailable(type(exc).__name__) from None
