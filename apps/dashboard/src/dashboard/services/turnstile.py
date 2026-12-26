"""Cloudflare Turnstile check that a registration comes from a person."""
import logging
import os

import httpx
from fastapi import HTTPException

from dashboard.services.upstream import UpstreamUnavailable, read_response

logger = logging.getLogger(__name__)
VERIFY_URL = 'https://challenges.cloudflare.com'
VERIFY_PATH = '/turnstile/v0/siteverify'
UNAVAILABLE = 'Registration is temporarily unavailable. Try again later.'


def turnstile_keys() -> tuple[str, str]:
    """Return the public site key and the secret key."""
    site_key, secret = os.getenv('TURNSTILE_SITE_KEY'), os.getenv('TURNSTILE_SECRET_KEY')
    if not site_key or not secret:
        raise HTTPException(503, UNAVAILABLE)
    return site_key, secret


async def verify_person(client: httpx.AsyncClient, token: str):
    _, secret = turnstile_keys()
    try:
        reply = await read_response(client, 'POST', VERIFY_URL, VERIFY_PATH, None, deadline=10, max_bytes=16 * 1024,
                                    accepted=(200,), data={'secret': secret, 'response': token})
        result = reply.json() if reply.status_code == 200 else None
    except (UpstreamUnavailable, ValueError):
        result = None
    if not isinstance(result, dict):
        logger.warning('Turnstile verification is unavailable')
        raise HTTPException(503, UNAVAILABLE)
    if result.get('success') is not True:
        logger.info('Turnstile rejected a registration: %s', result.get('error-codes'))
        raise HTTPException(400, 'The security check failed or expired. Try again.')
