"""Synthetic hourly disk usage for six volumes over 60 days (seeded)."""

import csv
import math
import random
from datetime import UTC, datetime, timedelta
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "backend" / "capacitycast" / "samples" / "storage-60d.csv"
START = datetime(2026, 10, 4, tzinfo=UTC)
r = random.Random(5)
H = 60 * 24
rows = []


def add(name, cap, f):
    for h in range(H):
        rows.append([(START + timedelta(hours=h)).isoformat().replace("+00:00", "Z"), name, round(max(0, f(h)), 2), cap])


# steady linear growth: full in ~40 days
add("postgres-data", 1000, lambda h: 560 + h / 24 * 6.5 + r.gauss(0, 1.5))
# log volume: daily sawtooth (logs grow all day, rotated at 02:00) on a slow trend
add("app-logs", 500, lambda h: 150 + h / 24 * 1.1 + ((h - 2) % 24) * 9.5 + r.gauss(0, 2))
# elasticsearch: steady, then a new index pattern doubles growth in the last 10 days
add("elasticsearch-hot", 2000, lambda h: 900 + h / 24 * 9 + (max(0, h - 50 * 24) / 24) ** 2 * 3.5 + 25 * math.sin(h / 24 * 2 * math.pi) + r.gauss(0, 4))
# flat cache
add("object-cache", 800, lambda h: 420 + 30 * math.sin(h / 24 * 2 * math.pi) + r.gauss(0, 3))
# kafka: retention keeps it bounded with a daily cycle
add("kafka-broker-1", 1500, lambda h: 980 + 120 * math.sin((h - 6) / 24 * 2 * math.pi) + h / 24 * 0.3 + r.gauss(0, 6))
# backups: nightly full backup + slow growth, close to the limit
add("backup-target", 4000, lambda h: 3150 + h / 24 * 7 + (300 if 1 <= h % 24 <= 5 else 0) + r.gauss(0, 5))

OUT.parent.mkdir(parents=True, exist_ok=True)
with OUT.open("w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["timestamp", "resource", "used_gb", "capacity_gb"])
    w.writerows(rows)
print(OUT.name, len(rows))
