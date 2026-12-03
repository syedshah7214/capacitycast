"""Storage capacity forecasting with Holt-Winters (additive trend + daily seasonality).

Why not a straight line? Disk usage on real systems has a daily rhythm (log rotation,
batch jobs, compaction) on top of a trend. A linear fit through a sawtooth either cries wolf
at every daily peak or misses the real exhaustion date. Holt-Winters separates level, trend
and season; parameters are chosen by minimising one-step-ahead error on the history.

Per volume we report the expected "full" moment, a pessimistic one (upper prediction band),
growth per day, a status, and a resize suggestion that covers the next 90 days.
"""

from __future__ import annotations

import csv
import io
import math
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

MAX_ROWS = 400_000


class ForecastError(ValueError):
    pass


@dataclass
class Fit:
    alpha: float
    beta: float
    gamma: float
    level: float
    trend: float
    season: list[float]
    sse: float
    resid_sd: float


def holt_winters(
    y: list[float], m: int, alpha: float, beta: float, gamma: float
) -> tuple[float, float, list[float], float, list[float]]:
    """Additive Holt-Winters. Returns final level, trend, seasonal states, SSE and residuals."""
    if len(y) < 2 * m:
        raise ForecastError(f"need at least {2 * m} points for a season of {m}")
    first, second = sum(y[:m]) / m, sum(y[m : 2 * m]) / m
    trend = (second - first) / m
    # de-trend the first season so the ramp is not mistaken for a daily pattern
    season = [y[i] - (first + trend * (i - (m - 1) / 2)) for i in range(m)]
    level = first + trend * (m - 1) / 2
    sse = 0.0
    resid = []
    for t in range(m, len(y)):
        s = season[t % m]
        pred = level + trend + s
        err = y[t] - pred
        sse += err * err
        resid.append(err)
        new_level = alpha * (y[t] - s) + (1 - alpha) * (level + trend)
        trend = beta * (new_level - level) + (1 - beta) * trend
        season[t % m] = gamma * (y[t] - new_level) + (1 - gamma) * s
        level = new_level
    return level, trend, season, sse, resid


def fit(y: list[float], m: int) -> Fit:
    best = None
    for a in (0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 0.9):
        for b in (0.001, 0.01, 0.05, 0.1, 0.2):
            for g in (0.01, 0.05, 0.1, 0.3):
                level, trend, season, sse, resid = holt_winters(y, m, a, b, g)
                if best is None or sse < best[0]:
                    best = (sse, a, b, g, level, trend, season, resid)
    sse, a, b, g, level, trend, season, resid = best
    n = max(1, len(resid) - 3)
    sd = math.sqrt(sum(r * r for r in resid) / n)
    return Fit(a, b, g, level, trend, season, sse, sd)


def forecast(f: Fit, n_hist: int, m: int, horizon: int) -> tuple[list[float], list[float], list[float]]:
    mean, lo, hi = [], [], []
    for h in range(1, horizon + 1):
        v = f.level + h * f.trend + f.season[(n_hist + h - 1) % m]
        # prediction interval widens with the horizon (random-walk-style approximation)
        band = 1.64 * f.resid_sd * math.sqrt(1 + h * f.alpha**2 + h * (h - 1) * f.beta**2 / 2)
        mean.append(v)
        lo.append(v - band)
        hi.append(v + band)
    return mean, lo, hi


def linear(y: list[float]) -> tuple[float, float]:
    n = len(y)
    mx = (n - 1) / 2
    my = sum(y) / n
    sxx = sum((i - mx) ** 2 for i in range(n))
    slope = sum((i - mx) * (v - my) for i, v in enumerate(y)) / sxx if sxx else 0.0
    return my - slope * mx, slope


def parse(text: str) -> dict[str, dict]:
    reader = csv.DictReader(io.StringIO(text))
    need = {"timestamp", "resource", "used_gb", "capacity_gb"}
    if not reader.fieldnames or not need <= set(reader.fieldnames):
        raise ForecastError("CSV needs columns: timestamp, resource, used_gb, capacity_gb")
    out: dict[str, dict] = {}
    for n, row in enumerate(reader, start=2):
        if n > MAX_ROWS:
            raise ForecastError(f"at most {MAX_ROWS:,} rows")
        try:
            ts = datetime.fromisoformat(row["timestamp"].strip().replace("Z", "+00:00"))
            used, cap = float(row["used_gb"]), float(row["capacity_gb"])
        except (ValueError, AttributeError) as exc:
            raise ForecastError(f"line {n}: invalid timestamp or number") from exc
        if not (math.isfinite(used) and math.isfinite(cap)) or used < 0 or cap <= 0:
            raise ForecastError(f"line {n}: used_gb must be >= 0 and capacity_gb > 0")
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=UTC)
        r = out.setdefault(row["resource"].strip()[:80] or "unnamed", {"t": [], "y": [], "cap": cap})
        r["t"].append(ts)
        r["y"].append(used)
        r["cap"] = cap
    if not out:
        raise ForecastError("no data rows")
    return out


def _hourly(ts: list[datetime], ys: list[float]) -> tuple[datetime, list[float]]:
    pairs = sorted(zip(ts, ys, strict=True))
    t0 = pairs[0][0].replace(minute=0, second=0, microsecond=0)
    nh = int((pairs[-1][0] - t0).total_seconds() // 3600) + 1
    buckets: list[list[float]] = [[] for _ in range(nh)]
    for t, v in pairs:
        buckets[int((t - t0).total_seconds() // 3600)].append(v)
    out, last = [], None
    for b in buckets:
        if b:
            last = sum(b) / len(b)
        out.append(last if last is not None else pairs[0][1])
    return t0, out


def analyze_resource(name: str, ts: list[datetime], ys: list[float], cap: float, horizon_days: int = 120) -> dict:
    t0, y = _hourly(ts, ys)
    if len(y) < 24 * 7:
        raise ForecastError(f"{name}: need at least 7 days of hourly data (got {len(y)} hours)")
    m = 24
    f = fit(y, m)
    H = horizon_days * 24
    mean, lo, hi = forecast(f, len(y), m, H)
    end = t0 + timedelta(hours=len(y) - 1)

    def first_cross(series: list[float]) -> datetime | None:
        for i, v in enumerate(series):
            if v >= cap:
                return end + timedelta(hours=i + 1)
        return None

    full_expected, full_worst = first_cross(mean), first_cross(hi)
    a, b = linear(y)
    lin_full = None
    if b > 0:
        steps = (cap - (a + b * (len(y) - 1))) / b
        lin_full = end + timedelta(hours=steps) if steps > 0 else end
    growth_day = f.trend * 24
    # compare growth on daily averages (hourly slopes are fooled by the daily sawtooth)
    daily = [sum(y[i : i + 24]) / 24 for i in range(len(y) % 24, len(y), 24)]
    recent = linear(daily[-7:])[1] if len(daily) >= 14 else 0.0
    older = linear(daily[:-7])[1] if len(daily) >= 14 else 0.0
    findings = []
    if y[-1] >= cap * 0.98:
        status = "FULL"
    elif full_worst and (full_worst - end).days < 7:
        status = "CRITICAL"
    elif full_worst and (full_worst - end).days < 30:
        status = "WARNING"
    else:
        status = "OK"
    if older > 0.05 and recent > 2 * older:
        findings.append(f"growth accelerated: {recent:.1f} GB/day in the last week vs {older:.1f} GB/day before")
    season_amp = max(f.season) - min(f.season)
    if season_amp > 0.05 * cap:
        findings.append(f"daily swing of {season_amp:.0f} GB — peaks, not averages, fill the disk")
    if lin_full and full_expected and abs((lin_full - full_expected).total_seconds()) > 3 * 86400:
        findings.append(
            f"a straight-line forecast would say {lin_full.date()} — {abs((lin_full - full_expected).days)} days off"
        )
    need_90 = max(y[-1], f.level + f.trend * 24 * 90 + max(f.season)) * 1.2
    resize = math.ceil(need_90 / 50) * 50 if need_90 > cap else None
    step = 3
    hist_t = [(t0 + timedelta(hours=i)).isoformat() for i in range(0, len(y), step)]
    fc_t = [(end + timedelta(hours=i + 1)).isoformat() for i in range(0, H, step)]
    return {
        "resource": name,
        "capacity_gb": cap,
        "used_gb": round(y[-1], 1),
        "used_pct": round(100 * y[-1] / cap, 1),
        "status": status,
        "growth_gb_per_day": round(growth_day, 2),
        "full_expected": full_expected.isoformat() if full_expected else None,
        "full_worst_case": full_worst.isoformat() if full_worst else None,
        "full_linear": lin_full.isoformat() if lin_full else None,
        "days_left": round((full_expected - end).total_seconds() / 86400, 1) if full_expected else None,
        "days_left_worst": round((full_worst - end).total_seconds() / 86400, 1) if full_worst else None,
        "resize_to_gb": resize,
        "findings": findings,
        "model": {
            "alpha": f.alpha,
            "beta": f.beta,
            "gamma": f.gamma,
            "resid_sd_gb": round(f.resid_sd, 3),
            "season_hours": m,
        },
        "history": {"t": hist_t, "y": [round(v, 2) for v in y[::step]]},
        "forecast": {
            "t": fc_t,
            "mean": [round(v, 2) for v in mean[::step]],
            "lo": [round(v, 2) for v in lo[::step]],
            "hi": [round(v, 2) for v in hi[::step]],
        },
        "as_of": end.isoformat(),
    }


ORDER = {"FULL": 0, "CRITICAL": 1, "WARNING": 2, "OK": 3}


def analyze(text: str, horizon_days: int = 120) -> dict:
    if not 7 <= horizon_days <= 365:
        raise ForecastError("horizon_days must be 7-365")
    data = parse(text)
    if len(data) > 200:
        raise ForecastError("at most 200 resources")
    res = [analyze_resource(k, v["t"], v["y"], v["cap"], horizon_days) for k, v in data.items()]
    res.sort(key=lambda r: (ORDER[r["status"]], r["days_left_worst"] if r["days_left_worst"] is not None else 1e9))
    counts = {s: sum(1 for r in res if r["status"] == s) for s in ORDER}
    return {"resources": res, "counts": counts, "horizon_days": horizon_days}
