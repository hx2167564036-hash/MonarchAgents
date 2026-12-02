"""Error classification: permanent provider errors must fail fast.

A 401/403/400/404 must never be retried as if it were a transient
connection problem, no matter what else the message text contains (a
provider request id, a token count, ...). Genuine 5xx/timeout errors stay
retryable.
"""

from __future__ import annotations

from researchcrew.llm import is_transient_error


class OpenAIAuthenticationError(Exception):
    pass


def test_auth_error_is_not_transient():
    exc = OpenAIAuthenticationError(
        "Error code: 401 - Authentication Fails, Your api key: ****alid "
        "is invalid (request_id: 893caa92-56ce-4a47-be73-3ac1adf704b5)"
    )
    assert is_transient_error(exc) is False


def test_bad_request_is_not_transient():
    assert is_transient_error(Exception("Error code: 400 - bad request")) is False


def test_server_error_stays_transient():
    assert is_transient_error(Exception("Error code: 503 - unavailable")) is True


def test_timeout_stays_transient():
    assert is_transient_error(Exception("Request timed out")) is True
