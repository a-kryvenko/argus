"""Registration checks that need no database."""
import httpx
import pytest
from dashboard.db.session import get_request_db_session
from dashboard.main import create_app
from dashboard.schemas.dashboard import Credentials, Registration
from fastapi.testclient import TestClient
from pydantic import ValidationError

ORIGIN = 'https://dashboard.test'
BODY = {'email': 'visitor@example.com', 'password': 'long-enough-password', 'turnstile_token': 'token'}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv('DASHBOARD_ORIGINS', ORIGIN)
    monkeypatch.setenv('TURNSTILE_SITE_KEY', 'site')
    monkeypatch.setenv('TURNSTILE_SECRET_KEY', 'secret')
    app = create_app()

    async def forbidden_session():
        class Unused:
            def __getattr__(self, name):
                pytest.fail('A rejected registration must not reach the database')
        yield Unused()

    app.dependency_overrides[get_request_db_session] = forbidden_session
    with TestClient(app, headers={'Origin': ORIGIN}) as value:
        yield value


def answer_with(client, handler):
    client.app.state.turnstile_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_registration_offers_the_public_key_only(client):
    response = client.get('/api/v1/dashboard/registration')
    assert response.json()['data'] == {'site_key': 'site'}


@pytest.mark.parametrize('missing', ['TURNSTILE_SITE_KEY', 'TURNSTILE_SECRET_KEY'])
def test_registration_is_closed_without_both_keys(client, monkeypatch, missing):
    monkeypatch.setenv(missing, '')
    assert client.get('/api/v1/dashboard/registration').status_code == 503
    assert client.post('/api/v1/dashboard/register', json=BODY).status_code == 503


def test_a_rejected_check_creates_nothing(client):
    requests = []

    def reject(request):
        requests.append((str(request.url), request.content))
        return httpx.Response(200, json={'success': False, 'error-codes': ['timeout-or-duplicate']})

    answer_with(client, reject)
    response = client.post('/api/v1/dashboard/register', json=BODY)
    assert response.status_code == 400
    assert response.json()['error']['message'] == 'The security check failed or expired. Try again.'
    assert requests == [('https://challenges.cloudflare.com/turnstile/v0/siteverify', b'secret=secret&response=token')]


@pytest.mark.parametrize('reply', [
    httpx.Response(500), httpx.Response(200, text='not json'), httpx.Response(200, json=['success']),
])
def test_an_unavailable_check_creates_nothing(client, reply):
    answer_with(client, lambda _: reply)
    assert client.post('/api/v1/dashboard/register', json=BODY).status_code == 503


def test_foreign_origins_cannot_register_or_change_accounts(client):
    headers = {'Origin': 'https://evil.example'}
    for path in ('register', 'me/sign-out-everywhere', 'me/delete', 'me/send-confirmation', 'me/confirm-email',
                 'password-reset', 'password-reset/confirm'):
        assert client.post(f'/api/v1/dashboard/{path}', json=BODY, headers=headers).status_code == 403
    assert client.patch('/api/v1/dashboard/me', json={}, headers=headers).status_code == 403


@pytest.mark.parametrize('missing', ['SMTP_HOST', 'MAIL_FROM'])
def test_password_reset_is_unavailable_without_mail_settings(client, monkeypatch, missing):
    monkeypatch.setenv('SMTP_HOST', 'smtp.test')
    monkeypatch.setenv('MAIL_FROM', 'noreply@example.com')
    monkeypatch.setenv(missing, '')
    response = client.post('/api/v1/dashboard/password-reset', json={'email': 'visitor@example.com'})
    assert response.status_code == 503
    assert response.json()['error']['message'] == 'We cannot send email right now. Try again later.'


@pytest.mark.parametrize('email', ['plain', 'a@b', 'a b@example.com', 'a@example.com\n', 'я@example.com', 'a@' + 'b' * 250 + '.com',
                                   '=?utf-8?q?victim?=@example.com', '=?utf-8?q?a=0ab?=@example.com'])
def test_invalid_emails_are_rejected(email):
    with pytest.raises(ValidationError):
        Registration(**{**BODY, 'email': email})


def test_every_registered_email_is_a_valid_sign_in_name():
    email = Registration(**{**BODY, 'email': "First.O'Neil+Argus@Example.co.uk"}).email
    assert email == "first.o'neil+argus@example.co.uk"
    assert Credentials(username=email, password='x').username == email
    with pytest.raises(ValidationError):
        Credentials(username='nul\x00', password='x')
