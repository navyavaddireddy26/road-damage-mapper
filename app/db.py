import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

DB_PATH = Path(__file__).with_name("reports.db")


def connect():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""CREATE TABLE IF NOT EXISTS reports (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at TEXT, latitude REAL, longitude REAL,
        damage TEXT, severity TEXT, action TEXT,
        confidence REAL, count INTEGER, demo INTEGER)""")
    return conn


def save_report(lat, lon, detections, severity, action, demo):
    row = (datetime.now().isoformat(timespec="seconds"), lat, lon,
           ", ".join(sorted({d["label"] for d in detections})),
           severity, action,
           max(d["confidence"] for d in detections),
           len(detections), int(demo))
    with closing(connect()) as conn, conn:
        conn.execute("""INSERT INTO reports
            (created_at, latitude, longitude, damage, severity,
             action, confidence, count, demo)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""", row)

        