"""Validate events.jsonl records from experiment.server.log_event.

Usage:
    python 실험/오다인_check_log.py [path/to/events.jsonl]
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

REQUIRED = ("ts", "anon_id", "event", "item_id", "position", "source")
EVENTS = {"session", "pick", "impression", "click", "like"}
SOURCES = {"A", "B", "both"}


def check_log(path: Path) -> list[str]:
    """Return human-readable errors; an empty list means no detected problems."""
    issues: list[str] = []
    records: list[tuple[int, dict]] = []
    try:
        stream = path.open(encoding="utf-8")
    except OSError as exc:
        return [f"파일을 열 수 없음: {exc}"]

    with stream:
        for line_no, raw in enumerate(stream, 1):
            if not raw.strip():
                continue
            try:
                row = json.loads(raw)
            except json.JSONDecodeError as exc:
                issues.append(f"줄 {line_no}: JSON 형식 오류 ({exc.msg})")
                continue
            if not isinstance(row, dict):
                issues.append(f"줄 {line_no}: JSON 객체가 아님")
                continue
            event = row.get("event")
            # All six keys are part of the JSONL schema. Values for item_id,
            # position and source may be null on session/pick events.
            missing = [key for key in REQUIRED if key not in row]
            if missing:
                issues.append(f"줄 {line_no}: 필수 칸 누락 ({', '.join(missing)})")
            for key in ("ts", "anon_id", "event"):
                if not row.get(key):
                    issues.append(f"줄 {line_no}: {key}가 비어 있음")
            if event not in EVENTS:
                issues.append(f"줄 {line_no}: 알 수 없는 event ({event!r})")
            if event == "impression":
                for key in ("item_id", "position", "source"):
                    if row.get(key) is None:
                        issues.append(f"줄 {line_no}: impression의 {key}가 비어 있음")
            if event in {"click", "like"}:
                for key in ("item_id", "position", "source"):
                    if row.get(key) is None:
                        issues.append(f"줄 {line_no}: {event}의 {key}가 비어 있음")
            if event in {"click", "like"} and row.get("source") not in SOURCES:
                issues.append(f"줄 {line_no}: {event}의 source 값이 올바르지 않음")
            records.append((line_no, row))

    by_user: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    for line_no, row in records:
        if row.get("anon_id"):
            by_user[str(row["anon_id"])].append((line_no, row))

    for anon_id, user_rows in by_user.items():
        impressions = [(n, r) for n, r in user_rows if r.get("event") == "impression"]
        # A session abandoned before recommendation has no impressions; only
        # validate participants who actually received a recommendation list.
        if impressions and len(impressions) != 12:
            issues.append(f"사용자 {anon_id}: impression {len(impressions)}개 (기대 12개)")
        shown = {r.get("item_id") for _, r in impressions}
        shown_so_far: set[str] = set()
        for line_no, row in user_rows:
            event, item_id = row.get("event"), row.get("item_id")
            if event in {"click", "like"} and item_id in shown and item_id not in shown_so_far:
                issues.append(
                    f"줄 {line_no}: 순서 오류 — {item_id!r}의 impression보다 {event}가 먼저 기록됨"
                )
            if row.get("event") in {"click", "like"} and row.get("item_id") not in shown:
                issues.append(f"줄 {line_no}: 노출되지 않은 상품 {row.get('item_id')!r}에 {row['event']}")
            if event == "impression" and item_id is not None:
                shown_so_far.add(item_id)
        seen: dict[str, set[str]] = defaultdict(set)
        for line_no, row in user_rows:
            event, item_id = row.get("event"), row.get("item_id")
            if event in {"click", "like"} and item_id is not None:
                if item_id in seen[event]:
                    issues.append(f"줄 {line_no}: 같은 상품 중복 {event} ({item_id})")
                seen[event].add(item_id)
    return issues


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("artifacts/logs/events.jsonl")
    issues = check_log(path)
    if issues:
        print(f"검사 결과: 문제 {len(issues)}건")
        for issue in issues:
            print(f"- {issue}")
        return 1
    print("검사 결과: 문제 없음")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
