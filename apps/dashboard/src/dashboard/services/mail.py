"""Plain-text messages sent through an SMTP service."""
import logging
import os
import smtplib
import ssl
from email.message import EmailMessage

from anyio import CapacityLimiter, to_thread

logger = logging.getLogger(__name__)
TIMEOUT_SECONDS = 10
_SENDERS = CapacityLimiter(2)


class MailUnavailable(Exception):
    pass


def mail_configured() -> bool:
    return bool(os.getenv('SMTP_HOST') and os.getenv('MAIL_FROM'))


def _connect() -> smtplib.SMTP:
    host, port = os.environ['SMTP_HOST'], int(os.getenv('SMTP_PORT') or 465)
    # Only a local test mailbox works without TLS.
    if os.getenv('SMTP_TLS', 'true').lower() == 'false':
        return smtplib.SMTP(host, port, timeout=TIMEOUT_SECONDS)
    return smtplib.SMTP_SSL(host, port, timeout=TIMEOUT_SECONDS, context=ssl.create_default_context())


def _send(message: EmailMessage):
    with _connect() as server:
        if os.getenv('SMTP_USER'):
            server.login(os.environ['SMTP_USER'], os.getenv('SMTP_PASSWORD', ''))
        server.send_message(message)


async def send_mail(to: str, subject: str, text: str, *, unsubscribe_url: str | None = None):
    """Send one message. Mail apps show their own unsubscribe button for `unsubscribe_url`, which must accept POST."""
    if not mail_configured():
        raise MailUnavailable('SMTP is not configured')
    try:
        message = EmailMessage()
        message['From'] = os.environ['MAIL_FROM']
        message['To'] = to
        message['Subject'] = subject
        if os.getenv('MAIL_REPLY_TO'):
            message['Reply-To'] = os.environ['MAIL_REPLY_TO']
        if unsubscribe_url is not None:
            message['List-Unsubscribe'] = f'<{unsubscribe_url}>'
            message['List-Unsubscribe-Post'] = 'List-Unsubscribe=One-Click'
        message.set_content(text)
        await to_thread.run_sync(_send, message, limiter=_SENDERS)
    except (OSError, smtplib.SMTPException, ValueError) as exc:
        # The error text can contain the recipient, so only its type is kept.
        raise MailUnavailable(type(exc).__name__) from None


async def send_in_background(to: str, subject: str, text: str):
    """Send after the response, where a failure can only be logged."""
    try:
        await send_mail(to, subject, text)
    except MailUnavailable as exc:
        logger.error('Could not send "%s": %s', subject, exc)
