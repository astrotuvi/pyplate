"""Tests of the token of the Gaia TAP service (process/tap.py)."""
from pyplate.config import config_from_dict
from pyplate.process.tap import TOKEN_ENV, tap_service

URL = 'https://gaia.aip.de/tap'


def authorization(service):
    return service._session.headers.get('Authorization')


def test_token_from_config(monkeypatch):
    monkeypatch.setenv(TOKEN_ENV, 'from-env')
    cfg = config_from_dict({'Catalog': {'tap_token': 'from-config'}})
    assert cfg.catalog.tap_token == 'from-config'
    assert authorization(tap_service(URL, cfg.catalog.tap_token)) == \
        'Token from-config'


def test_token_from_environment(monkeypatch):
    monkeypatch.setenv(TOKEN_ENV, 'from-env')
    assert config_from_dict({}).catalog.tap_token == ''
    assert authorization(tap_service(URL)) == 'Token from-env'


def test_no_token(monkeypatch):
    monkeypatch.delenv(TOKEN_ENV, raising=False)
    assert authorization(tap_service(URL)) is None
