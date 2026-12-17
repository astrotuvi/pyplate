"""TAP service of the Gaia catalogue, with the user's token."""
import os

import pyvo
import requests

# Environment variable with the token, used when none is given
TOKEN_ENV = 'GAIA_AIP_TOKEN'


def tap_service(url: str, token: str = '') -> pyvo.dal.TAPService:
    """
    TAP service at ``url``. The token (from ``[Catalog] tap_token``, or if
    empty from the environment variable ``GAIA_AIP_TOKEN``) is sent in the
    ``Authorization`` header, as gaia.aip.de expects; without one the
    queries are anonymous.

    """
    token = token or os.environ.get(TOKEN_ENV, '')

    if not token:
        return pyvo.dal.TAPService(url)

    session = requests.Session()
    session.headers['Authorization'] = 'Token ' + token
    return pyvo.dal.TAPService(url, session=session)
