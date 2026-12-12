"""Test that the Open-Meteo answer is turned into one column per variable and place."""

from elpris import weather

POINTS = {
    "wind": {"north": (57.0, 9.0), "south": (55.0, 9.0)},
    "solar": {"east": (55.5, 12.0)},
}


class FakeResponse:
    status_code = 200

    def __init__(self, body):
        self.body = body

    def raise_for_status(self):
        pass

    def json(self):
        return self.body


def fake_get(url, params, timeout):
    """Answer like Open-Meteo: a list for several places, a single object for one place."""
    name = params["hourly"]
    assert name.endswith(
        "_previous_day2"
    )  # forecasts made 48 hours ahead, before the auction
    hours = ["2025-01-01T00:00", "2025-01-01T01:00"]
    places = params["latitude"].split(",")
    answers = [
        {"hourly": {"time": hours, name: [float(i), float(i) + 0.5]}}
        for i in range(len(places))
    ]
    return FakeResponse(answers if len(answers) > 1 else answers[0])


def test_one_column_per_variable_and_place(monkeypatch):
    monkeypatch.setattr(weather.requests, "get", fake_get)
    data = weather.fetch_weather("2025-01-01", "2025-01-01", points=POINTS)

    assert list(data.columns) == ["hour_utc", *weather.weather_columns(POINTS)]
    assert data["hour_utc"].tolist() == ["2025-01-01T00:00:00", "2025-01-01T01:00:00"]
    assert data["wind_south"].tolist() == [1.0, 1.5]
    assert data["solar_east"].tolist() == [0.0, 0.5]
