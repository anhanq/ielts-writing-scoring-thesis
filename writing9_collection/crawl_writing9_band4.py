#!/usr/bin/env python3
"""Collect Writing9 Task 2 samples from selected band 4–9 listing URLs."""

import argparse
import csv
import json
import math
import re
import sqlite3
import sys
import time
from contextlib import closing
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen
from urllib.robotparser import RobotFileParser


BASE_URL = "https://writing9.com"
LISTING_PAGES = (
    (4, 0), (4, 5),
    (5, 0), (5, 5),
    (6, 0), (6, 5),
    (7, 0), (7, 5),
    (8, 0), (8, 5),
    (9, 0),
)
USER_AGENT = "Writing9BandArchiveResearch/1.0"
DEFAULT_OUTPUT = Path.home() / "writing9_samples"
CSV_NAME = "writing9_task2_bands_4_to_9.csv"
STATE_NAME = "writing9_selected_pages_state.sqlite3"
TRAITS = {
    "task_response": "taBand",
    "coherence_cohesion": "coherenceBand",
    "lexical_resource": "lexicalBand",
    "grammatical_range_accuracy": "grammaticBand",
}
CSV_FIELDS = (
    "essay_id", "prompt", "essay", *TRAITS, "overall_score",
    "listing_band", "listing_url", "source_url", "score_source", "collected_at_utc",
)
RETRYABLE = {408, 429, 500, 502, 503, 504}


class CrawlBlocked(RuntimeError):
    """The server or network is unavailable for the remainder of this run."""


class NextData(HTMLParser):
    def __init__(self):
        super().__init__()
        self.reading = False
        self.chunks = []

    def handle_starttag(self, tag, attrs):
        if tag == "script" and dict(attrs).get("id") == "__NEXT_DATA__":
            self.reading = True

    def handle_data(self, data):
        if self.reading:
            self.chunks.append(data)

    def handle_endtag(self, tag):
        if tag == "script":
            self.reading = False


def page_props(html, route):
    parser = NextData()
    parser.feed(html)
    if not parser.chunks:
        raise ValueError("The page does not contain Writing9's embedded data.")
    payload = json.loads("".join(parser.chunks))
    if payload.get("page") != route:
        raise ValueError(f"Unexpected Writing9 page type: {payload.get('page')!r}")
    return payload["props"]["pageProps"]


def retry_delay(header, fallback):
    if not header:
        return fallback
    try:
        return max(fallback, int(header))
    except ValueError:
        try:
            seconds = (parsedate_to_datetime(header) - datetime.now(timezone.utc)).total_seconds()
        except (TypeError, ValueError, OverflowError):
            return fallback
        return max(fallback, seconds)


class Writing9:
    def __init__(self, delay):
        self.delay = delay
        self.next_request_at = 0.0
        self.robots = RobotFileParser()
        try:
            rules = self.request(f"{BASE_URL}/robots.txt")
        except HTTPError as exc:
            if exc.code not in {404, 410}:
                raise
            rules = ""
        self.robots.parse(rules.splitlines())
        self.delay = max(self.delay, self.robots.crawl_delay(USER_AGENT) or 0)
        rate = self.robots.request_rate(USER_AGENT)
        if rate and rate.requests > 0:
            self.delay = max(self.delay, rate.seconds / rate.requests)

    def request(self, url):
        for attempt in range(3):
            time.sleep(max(0, self.next_request_at - time.monotonic()))
            request = Request(url, headers={"User-Agent": USER_AGENT})
            try:
                with urlopen(request, timeout=30) as response:
                    if urlsplit(response.geturl()).hostname != "writing9.com":
                        raise CrawlBlocked(f"Writing9 redirected outside its host: {url}")
                    return response.read().decode(response.headers.get_content_charset() or "utf-8")
            except HTTPError as exc:
                if exc.code in {401, 403}:
                    raise CrawlBlocked(f"Writing9 returned HTTP {exc.code}: {url}") from exc
                if exc.code not in RETRYABLE:
                    raise
                if attempt == 2:
                    raise CrawlBlocked(f"Writing9 still returns HTTP {exc.code}: {url}") from exc
                wait = retry_delay(exc.headers.get("Retry-After"), 2 ** (attempt + 1))
                self.next_request_at = time.monotonic() + wait
            except (URLError, TimeoutError) as exc:
                if attempt == 2:
                    raise CrawlBlocked(f"Connection to Writing9 failed: {exc}") from exc
                self.next_request_at = time.monotonic() + 2 ** (attempt + 1)
            finally:
                self.next_request_at = max(self.next_request_at, time.monotonic() + self.delay)

    def page(self, url, route):
        if not self.robots.can_fetch(USER_AGENT, url):
            raise CrawlBlocked(f"Writing9 robots.txt disallows {url}")
        return page_props(self.request(url), route)


def read_listing(props, band, page, listing_url):
    if props.get("page") != page or props.get("band") != band:
        raise ValueError(f"Writing9 returned a different page than {listing_url}.")
    records = props.get("data")
    if not isinstance(records, list) or not records:
        raise ValueError(f"Empty or invalid listing: {listing_url}")

    entries = []
    for item in records:
        essay_id = item["_id"]
        slug = item["slug"]
        if not isinstance(essay_id, str) or not re.fullmatch(r"[0-9a-fA-F]{24}", essay_id):
            raise ValueError(f"Unexpected essay ID on {listing_url}.")
        if not isinstance(slug, str) or not slug:
            raise ValueError(f"Missing URL slug for essay {essay_id}.")
        url = f"{BASE_URL}/text/{essay_id}-{quote(slug, safe='-')}"
        entries.append((essay_id, url, score_number(item.get("band")), listing_url))
    return entries


def score_number(value):
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return None
    try:
        n = float(value)
    except (ValueError, OverflowError):
        return None
    return n if 0 <= n <= 9 else None


def read_essay(props, essay_id, url, listing_band, listing_url):
    source = props["text"]
    if source["_id"] != essay_id:
        raise ValueError(f"Expected essay {essay_id}, received {source['_id']}.")
    task = source.get("task")
    if not isinstance(task, str) or not task.strip():
        raise ValueError("Writing9 did not supply a task type.")
    if task.strip().casefold() != "essay":
        return None

    prompt, essay = source.get("question"), source.get("text")
    if not all(isinstance(value, str) and value.strip() for value in (prompt, essay)):
        raise ValueError("Writing9 did not supply both the prompt and the essay.")

    bands = (props.get("results") or {}).get("bands") or {}
    overall = score_number(bands.get("band"))
    if overall is None:
        overall = score_number(source.get("band"))
    return {
        "essay_id": essay_id,
        "prompt": prompt,
        "essay": essay,
        **{column: score_number(bands.get(key)) for column, key in TRAITS.items()},
        "overall_score": overall,
        "listing_band": listing_band,
        "listing_url": listing_url,
        "source_url": url,
        "score_source": "writing9",
        "collected_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def init_database(db):
    db.executescript("""
        CREATE TABLE IF NOT EXISTS pages (
            url TEXT PRIMARY KEY
        );
        CREATE TABLE IF NOT EXISTS essays (
            essay_id TEXT PRIMARY KEY,
            url TEXT NOT NULL,
            listing_band REAL,
            listing_url TEXT NOT NULL REFERENCES pages(url),
            status TEXT NOT NULL DEFAULT 'pending',
            record_json TEXT,
            error TEXT
        );
    """)


def collect_listing(db, client, band, page, listing_url):
    saved = db.execute("SELECT 1 FROM pages WHERE url = ?", (listing_url,)).fetchone()
    if saved is None:
        props = client.page(listing_url, "/band/[band]/[page]")
        entries = read_listing(props, band, page, listing_url)
        with db:
            inserted = db.execute("INSERT OR IGNORE INTO pages VALUES (?)", (listing_url,))
            if inserted.rowcount:
                db.executemany("""
                    INSERT OR IGNORE INTO essays (essay_id, url, listing_band, listing_url)
                    VALUES (?, ?, ?, ?)
                """, entries)

    pending = db.execute("""
        SELECT essay_id, url, listing_band FROM essays
        WHERE listing_url = ? AND status = 'pending' ORDER BY rowid
    """, (listing_url,)).fetchall()
    print(f"{listing_url}: {len(pending)} detail pages to read", file=sys.stderr)
    for essay_id, url, listing_band in pending:
        try:
            props = client.page(url, "/text/[id]")
            row = read_essay(props, essay_id, url, listing_band, listing_url)
        except (HTTPError, KeyError, ValueError, TypeError, AttributeError) as exc:
            with db:
                db.execute("UPDATE essays SET error = ? WHERE essay_id = ?", (str(exc), essay_id))
            print(f"Pending {essay_id}: {exc}", file=sys.stderr)
            continue

        status = "task2" if row is not None else "other_task"
        record = json.dumps(row, ensure_ascii=False) if row is not None else None
        with db:
            db.execute("""
                UPDATE essays SET status = ?, record_json = ?, error = NULL WHERE essay_id = ?
            """, (status, record, essay_id))


def collect(db, client):
    for band, page in LISTING_PAGES:
        listing_url = f"{BASE_URL}/band/{band}/{page}"
        try:
            collect_listing(db, client, band, page, listing_url)
        except (HTTPError, KeyError, ValueError, TypeError, AttributeError) as exc:
            print(f"Listing pending ({listing_url}): {exc}", file=sys.stderr)

    reached = db.execute("SELECT COUNT(*) FROM pages").fetchone()[0]
    print(f"Listing pages read: {reached}/{len(LISTING_PAGES)}.", file=sys.stderr)
    missing_pages = len(LISTING_PAGES) - reached
    pending = db.execute("SELECT COUNT(*) FROM essays WHERE status = 'pending'").fetchone()[0]
    return missing_pages, pending


def export_csv(db, destination):
    written = missing_scores = 0
    stream = NamedTemporaryFile(
        mode="w", dir=destination.parent, suffix=".csv.tmp", newline="", encoding="utf-8", delete=False,
    )
    temporary = Path(stream.name)
    try:
        with stream:
            writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
            writer.writeheader()
            records = db.execute("SELECT record_json FROM essays WHERE status = 'task2' ORDER BY rowid")
            for (record,) in records:
                row = json.loads(record)
                writer.writerow(row)
                written += 1
                missing_scores += any(row[key] is None for key in (*TRAITS, "overall_score"))
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return written, missing_scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT,
                        help="standalone output directory (default: %(default)s)")
    parser.add_argument("--delay", type=float, default=1.5,
                        help="minimum seconds between requests (default: %(default)s)")
    args = parser.parse_args()
    if not math.isfinite(args.delay) or args.delay < 1:
        parser.error("--delay must be a finite number of at least 1 second")

    output = args.output_dir.expanduser()
    try:
        client = Writing9(args.delay)
        output.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(output / STATE_NAME)) as db:
            init_database(db)
            exit_code = 0
            try:
                missing_pages, pending = collect(db, client)
                if missing_pages or pending:
                    print(
                        f"Pending: {missing_pages} listings and {pending} detail pages. "
                        "Rerun to retry them.",
                        file=sys.stderr,
                    )
                    exit_code = 1
            except KeyboardInterrupt:
                print("Interrupted. Progress saved; rerun to resume.", file=sys.stderr)
                exit_code = 130
            except (CrawlBlocked, OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                print(f"Crawl stopped: {exc}", file=sys.stderr)
                exit_code = 1
            if db.execute("SELECT 1 FROM pages LIMIT 1").fetchone():
                path = output / CSV_NAME
                written, missing = export_csv(db, path)
                print(f"{path}: {written} Task 2 essays, {missing} with missing scores.")
            return exit_code
    except (CrawlBlocked, OSError, sqlite3.Error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
