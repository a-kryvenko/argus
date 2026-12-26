"""Messages handed to the SMTP service."""
import asyncio
import smtplib
import ssl
from unittest.mock import MagicMock

import pytest
from dashboard.services.mail import MailUnavailable, send_in_background, send_mail

MESSAGE = ('visitor@example.com', 'Subject', 'Text with a link\n')


@pytest.fixture
def smtp(monkeypatch):
    for name in ('SMTP_PORT', 'SMTP_TLS'):
        monkeypatch.delenv(name, raising=False)
    for name, value in {'SMTP_HOST': 'smtp.test', 'SMTP_USER': 'user', 'SMTP_PASSWORD': 'key',
                        'MAIL_FROM': 'noreply@example.com', 'MAIL_REPLY_TO': 'contact@example.com'}.items():
        monkeypatch.setenv(name, value)
    mocks = MagicMock()
    monkeypatch.setattr(smtplib, 'SMTP', mocks.plain)
    monkeypatch.setattr(smtplib, 'SMTP_SSL', mocks.encrypted)
    return mocks


def test_mail_goes_over_verified_tls_with_the_configured_sender(smtp):
    asyncio.run(send_mail(*MESSAGE))
    smtp.plain.assert_not_called()
    assert smtp.encrypted.call_args.args == ('smtp.test', 465)
    context = smtp.encrypted.call_args.kwargs['context']
    assert context.verify_mode == ssl.CERT_REQUIRED and context.check_hostname
    server = smtp.encrypted.return_value.__enter__.return_value
    server.login.assert_called_once_with('user', 'key')
    message = server.send_message.call_args.args[0]
    assert {name: message[name] for name in ('From', 'To', 'Reply-To', 'Subject')} == {
        'From': 'noreply@example.com', 'To': 'visitor@example.com', 'Reply-To': 'contact@example.com', 'Subject': 'Subject'}
    assert message.get_content() == 'Text with a link\n'


def test_a_local_mailbox_works_without_tls_and_credentials(smtp, monkeypatch):
    for name, value in {'SMTP_TLS': 'false', 'SMTP_PORT': '1025', 'SMTP_USER': '', 'MAIL_REPLY_TO': ''}.items():
        monkeypatch.setenv(name, value)
    asyncio.run(send_mail(*MESSAGE))
    smtp.encrypted.assert_not_called()
    assert smtp.plain.call_args.args == ('smtp.test', 1025)
    server = smtp.plain.return_value.__enter__.return_value
    server.login.assert_not_called()
    assert server.send_message.call_args.args[0]['Reply-To'] is None


def test_an_address_that_makes_no_valid_header_is_a_mail_failure(smtp):
    with pytest.raises(MailUnavailable):
        asyncio.run(send_mail('=?utf-8?q?a=0ab?=@example.com', 'Subject', 'Text'))
    smtp.encrypted.assert_not_called()


@pytest.mark.parametrize('error', [
    TimeoutError(), ConnectionRefusedError(),
    smtplib.SMTPRecipientsRefused({'visitor@example.com': (550, b'no')}),
])
def test_a_failure_is_reported_without_the_recipient(smtp, caplog, error):
    smtp.encrypted.return_value.__enter__.return_value.send_message.side_effect = error
    with pytest.raises(MailUnavailable) as raised:
        asyncio.run(send_mail(*MESSAGE))
    assert str(raised.value) == type(error).__name__
    asyncio.run(send_in_background(*MESSAGE))
    assert type(error).__name__ in caplog.text
    assert 'visitor@example.com' not in caplog.text
