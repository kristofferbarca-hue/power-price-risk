"""Test how the answers from JAO's auction results are read."""

import pytest
import requests

from elpris import viking


def answer(status: int, body: str) -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response._content = body.encode()
    return response


def test_a_refused_request_is_reported_as_refused(monkeypatch):
    refused = answer(403, "<html>403 Forbidden</html>")
    monkeypatch.setattr(viking.requests, "post", lambda *args, **kwargs: refused)

    with pytest.raises(requests.HTTPError, match="403"):
        viking.post({})


def test_a_period_without_auctions_is_empty(monkeypatch):
    empty = answer(400, '{"message": "No Data found"}')
    monkeypatch.setattr(viking.requests, "post", lambda *args, **kwargs: empty)

    assert viking.post({}) == []
