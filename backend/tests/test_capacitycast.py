import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from capacitycast import cli
from capacitycast.api import app
from capacitycast.forecast import ForecastError, analyze, fit, forecast, holt_winters, linear, parse

SAMPLE = Path(__file__).resolve().parents[1] / "capacitycast" / "samples" / "storage-60d.csv"
client = TestClient(app)


def make_csv(rows_fn, days=14, name="vol", cap=100.0):
    start = datetime(2026, 1, 1, tzinfo=UTC)
    lines = ["timestamp,resource,used_gb,capacity_gb"]
    for h in range(days * 24):
        lines.append(f"{(start + timedelta(hours=h)).isoformat()},{name},{rows_fn(h):.3f},{cap}")
    return "\n".join(lines)


def test_holt_winters_recovers_trend_and_season():
    y = [10 + 0.5 * h + 5 * math.sin(2 * math.pi * h / 24) for h in range(24 * 10)]
    f = fit(y, 24)
    assert f.trend == pytest.approx(0.5, abs=0.05)
    assert max(f.season) - min(f.season) == pytest.approx(10, abs=1.5)
    mean, lo, hi = forecast(f, len(y), 24, 48)
    expected = 10 + 0.5 * (len(y) + 47) + 5 * math.sin(2 * math.pi * (len(y) + 47) / 24)
    assert mean[-1] == pytest.approx(expected, abs=1.5)
    assert all(lo_ <= m <= hi_ for lo_, m, hi_ in zip(lo, mean, hi, strict=True))
    assert hi[-1] - lo[-1] >= hi[0] - lo[0]


def test_holt_winters_needs_two_seasons():
    with pytest.raises(ForecastError):
        holt_winters([1.0] * 30, 24, 0.5, 0.1, 0.1)


def test_linear_fit():
    a, b = linear([1, 3, 5, 7])
    assert (a, b) == (1, 2)


def test_linear_growth_full_date():
    # 50 GB + 1 GB/day on a 100 GB disk -> after 14 days at 64 GB, full in ~36 days
    res = analyze(make_csv(lambda h: 50 + h / 24), 120)["resources"][0]
    assert res["days_left"] == pytest.approx(36, abs=1.5)
    assert res["status"] == "OK"
    assert res["growth_gb_per_day"] == pytest.approx(1, abs=0.1)
    assert res["resize_to_gb"] == 200


def test_status_levels():
    crit = analyze(make_csv(lambda h: 80 + h / 24))["resources"][0]  # 94 GB, +1/day
    assert crit["status"] == "CRITICAL"
    full = analyze(make_csv(lambda h: 99.5))["resources"][0]
    assert full["status"] == "FULL"
    flat = analyze(make_csv(lambda h: 40 + math.sin(h)))["resources"][0]
    assert flat["status"] == "OK" and flat["days_left"] is None and flat["resize_to_gb"] is None


def test_sawtooth_finding_and_linear_disagreement():
    # logs grow 3 GB/h all day and are rotated nightly, slow trend underneath
    res = analyze(make_csv(lambda h: 20 + h / 24 * 0.5 + (h % 24) * 3, days=21))["resources"][0]
    assert any("daily swing" in f for f in res["findings"])
    assert any("straight-line" in f for f in res["findings"])
    # the daily peak (~89 GB) hits capacity long before the average does
    assert res["days_left_worst"] < 30


def test_acceleration_detected():
    res = analyze(make_csv(lambda h: 10 + h / 24 * (0.3 if h < 24 * 14 else 3), days=21, cap=1000))["resources"][0]
    assert any("accelerated" in f for f in res["findings"])


def test_sample_fleet():
    res = analyze(SAMPLE.read_text())
    by = {r["resource"]: r for r in res["resources"]}
    assert res["resources"][0]["resource"] == "elasticsearch-hot"
    assert by["elasticsearch-hot"]["status"] == "CRITICAL"
    assert by["postgres-data"]["status"] == "WARNING"
    assert by["object-cache"]["status"] == "OK"
    assert by["kafka-broker-1"]["days_left"] is None
    assert sum(res["counts"].values()) == 6


@pytest.mark.parametrize(
    ("text", "msg"),
    [
        ("a,b\n1,2", "columns"),
        ("timestamp,resource,used_gb,capacity_gb\nnope,x,1,2", "invalid"),
        ("timestamp,resource,used_gb,capacity_gb\n2026-01-01T00:00:00,x,-1,2", ">= 0"),
        ("timestamp,resource,used_gb,capacity_gb\n2026-01-01T00:00:00,x,nan,2", ">= 0"),
        ("timestamp,resource,used_gb,capacity_gb\n", "no data"),
        ("timestamp,resource,used_gb,capacity_gb\n2026-01-01T00:00:00Z,x,1,2", "7 days"),
    ],
)
def test_bad_input(text, msg):
    with pytest.raises(ForecastError, match=msg):
        analyze(text)


def test_horizon_bounds_and_parse_naive_time():
    with pytest.raises(ForecastError):
        analyze("x", horizon_days=3)
    d = parse("timestamp,resource,used_gb,capacity_gb\n2026-01-01 05:00,,1,2")
    assert d["unnamed"]["t"][0].tzinfo is not None


def test_irregular_samples_are_bucketed():
    start = datetime(2026, 1, 1, tzinfo=UTC)
    lines = ["timestamp,resource,used_gb,capacity_gb"]
    for m in range(0, 10 * 24 * 60, 20):  # every 20 minutes with a 6-hour gap
        if 30 * 60 <= m < 36 * 60:
            continue
        lines.append(f"{(start + timedelta(minutes=m)).isoformat()},v,{10 + m / 1440:.3f},100")
    r = analyze("\n".join(lines))["resources"][0]
    assert r["growth_gb_per_day"] == pytest.approx(1, abs=0.15)


def test_api_sample_and_headers():
    r = client.post("/api/forecast", json={"sample": "storage-60d", "horizon_days": 60})
    assert r.status_code == 200
    body = r.json()
    assert body["source"] == "sample 'storage-60d'" and body["horizon_days"] == 60
    assert len(body["resources"][0]["forecast"]["t"]) == 60 * 8
    assert r.headers["x-content-type-options"] == "nosniff"
    page = client.get("/")
    assert "CapacityCast" in page.text and "Content-Security-Policy" in page.headers
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/api/samples").json() == ["storage-60d"]


def test_api_upload_and_errors():
    ok = client.post("/api/forecast", json={"csv": make_csv(lambda h: 50 + h / 24), "sample": None})
    assert ok.status_code == 200 and ok.json()["source"] == "upload"
    assert client.post("/api/forecast", json={"csv": "a,b\n1,2"}).status_code == 422
    assert client.post("/api/forecast", json={"sample": None}).status_code == 422
    assert client.post("/api/forecast", json={"sample": "nope"}).status_code == 422
    big = client.post(
        "/api/forecast", content=b"x", headers={"content-length": "999999999", "content-type": "application/json"}
    )
    assert big.status_code == 413


def test_cli(tmp_path, capsys):
    assert cli.main(["forecast", str(SAMPLE)]) == 1
    out = capsys.readouterr().out
    assert "CRITICAL elasticsearch-hot" in out and "resize to" in out
    healthy = tmp_path / "ok.csv"
    healthy.write_text(make_csv(lambda h: 30 + math.sin(h)))
    assert cli.main(["forecast", str(healthy), "--format", "json"]) == 0
    assert json.loads(capsys.readouterr().out)["counts"]["OK"] == 1
    bad = tmp_path / "bad.csv"
    bad.write_text("a\n1")
    assert cli.main(["forecast", str(bad)]) == 2
    assert cli.main(["forecast", str(tmp_path / "missing.csv")]) == 2
