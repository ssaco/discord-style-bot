"""SQLite 기반 말투 분석 캐시 및 캡처 이미지 학습 메시지 영구 저장소."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List, Optional, Sequence

from collector import CollectedMessage
from period_parser import ActivityPeriod, KST
from style_engine import StyleProfile


def _dt_to_iso(dt: Optional[datetime]) -> Optional[str]:
    if dt is None:
        return None
    return dt.astimezone(timezone.utc).isoformat()


def _iso_to_dt(raw: Optional[str]) -> Optional[datetime]:
    if not raw:
        return None
    return datetime.fromisoformat(raw).astimezone(timezone.utc)


@dataclass(frozen=True)
class LoreEntry:
    """서버별 배경지식/별명/관계 맥락 단건."""

    id: int
    guild_id: int
    target_member_id: Optional[int]
    target_label: str
    content: str
    added_by: str
    created_at: datetime


@dataclass(frozen=True)
class CachedStyleEntry:
    """캐시에 저장된 말투 분석 결과 메타데이터 포함 엔트리."""

    guild_id: int
    member_id: int
    member_name: str
    channel_scope_id: int  # 0이면 전체 채널, 양수면 특정 채널 ID
    period_key: str
    period_label: str
    is_fixed_period: bool
    profile: StyleProfile
    scanned_channels: int
    discord_message_count: int
    capture_message_count: int
    hit_count: int
    created_at: datetime
    last_used_at: datetime


class StyleCacheStore:
    """인기 활동시기 말투 프로필 캐싱 + 캡처 이미지 발화 저장소."""

    def __init__(self, db_path: str = "data/bot_cache.db") -> None:
        self._db_path = db_path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS style_profile_cache (
                    guild_id INTEGER NOT NULL,
                    member_id INTEGER NOT NULL,
                    channel_scope_id INTEGER NOT NULL DEFAULT 0,
                    period_key TEXT NOT NULL,
                    member_name TEXT NOT NULL,
                    period_label TEXT NOT NULL,
                    is_fixed_period INTEGER NOT NULL DEFAULT 0,
                    profile_json TEXT NOT NULL,
                    scanned_channels INTEGER NOT NULL DEFAULT 0,
                    discord_message_count INTEGER NOT NULL DEFAULT 0,
                    capture_message_count INTEGER NOT NULL DEFAULT 0,
                    hit_count INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    last_used_at TEXT NOT NULL,
                    PRIMARY KEY (guild_id, member_id, channel_scope_id, period_key)
                );

                CREATE INDEX IF NOT EXISTS idx_cache_popular
                ON style_profile_cache (guild_id, hit_count DESC, last_used_at DESC);

                CREATE TABLE IF NOT EXISTS capture_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    guild_id INTEGER NOT NULL,
                    member_id INTEGER NOT NULL,
                    period_key TEXT NOT NULL,
                    period_label TEXT NOT NULL,
                    start_utc TEXT,
                    end_utc TEXT,
                    content TEXT NOT NULL,
                    source_filename TEXT NOT NULL,
                    uploaded_by TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_capture_member
                ON capture_messages (guild_id, member_id);

                CREATE TABLE IF NOT EXISTS server_lore (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    guild_id INTEGER NOT NULL,
                    target_member_id INTEGER,
                    target_label TEXT NOT NULL DEFAULT '',
                    content TEXT NOT NULL,
                    added_by TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_lore_guild
                ON server_lore (guild_id, id);

                CREATE TABLE IF NOT EXISTS scanned_gallery_images (
                    guild_id INTEGER NOT NULL,
                    member_id INTEGER NOT NULL,
                    attachment_id INTEGER NOT NULL,
                    channel_name TEXT NOT NULL,
                    extracted_count INTEGER NOT NULL DEFAULT 0,
                    scanned_at TEXT NOT NULL,
                    PRIMARY KEY (guild_id, member_id, attachment_id)
                );

                CREATE INDEX IF NOT EXISTS idx_scanned_gallery_member
                ON scanned_gallery_images (guild_id, member_id);
                """
            )

    def get_cached_profile(
        self,
        *,
        guild_id: int,
        member_id: int,
        period: ActivityPeriod,
        channel_scope_id: int = 0,
        open_ttl_hours: int = 24,
        now_utc: Optional[datetime] = None,
    ) -> Optional[CachedStyleEntry]:
        """조건에 맞는 유효한 캐시가 있으면 hit_count를 증가시키고 반환한다."""
        now = now_utc.astimezone(timezone.utc) if now_utc else datetime.now(timezone.utc)

        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM style_profile_cache
                WHERE guild_id = ? AND member_id = ? AND channel_scope_id = ? AND period_key = ?
                """,
                (guild_id, member_id, channel_scope_id, period.cache_key),
            ).fetchone()

            if row is None:
                return None

            created_at = _iso_to_dt(row["created_at"]) or now
            is_fixed = bool(row["is_fixed_period"])

            # 진행 중이거나 열려 있는 기간(전체, 최근 N개월 등)은 TTL 경과 시 재분석
            if not is_fixed and (now - created_at) > timedelta(hours=open_ttl_hours):
                return None

            new_hits = int(row["hit_count"]) + 1
            now_iso = _dt_to_iso(now)
            conn.execute(
                """
                UPDATE style_profile_cache
                SET hit_count = ?, last_used_at = ?
                WHERE guild_id = ? AND member_id = ? AND channel_scope_id = ? AND period_key = ?
                """,
                (new_hits, now_iso, guild_id, member_id, channel_scope_id, period.cache_key),
            )

            profile = StyleProfile.from_dict(json.loads(row["profile_json"]))
            return CachedStyleEntry(
                guild_id=int(row["guild_id"]),
                member_id=int(row["member_id"]),
                member_name=str(row["member_name"]),
                channel_scope_id=int(row["channel_scope_id"]),
                period_key=str(row["period_key"]),
                period_label=str(row["period_label"]),
                is_fixed_period=is_fixed,
                profile=profile,
                scanned_channels=int(row["scanned_channels"]),
                discord_message_count=int(row["discord_message_count"]),
                capture_message_count=int(row["capture_message_count"]),
                hit_count=new_hits,
                created_at=created_at,
                last_used_at=now,
            )

    def save_profile(
        self,
        *,
        guild_id: int,
        member_id: int,
        member_name: str,
        period: ActivityPeriod,
        profile: StyleProfile,
        channel_scope_id: int = 0,
        scanned_channels: int = 0,
        discord_message_count: int = 0,
        capture_message_count: int = 0,
        now_utc: Optional[datetime] = None,
    ) -> CachedStyleEntry:
        """분석된 말투 프로필을 캐시에 저장(또는 갱신)한다."""
        now = now_utc.astimezone(timezone.utc) if now_utc else datetime.now(timezone.utc)
        now_iso = _dt_to_iso(now)
        is_fixed = period.is_fixed_past(now)
        profile_json = json.dumps(profile.to_dict(), ensure_ascii=False)

        with self._connect() as conn:
            existing = conn.execute(
                """
                SELECT hit_count FROM style_profile_cache
                WHERE guild_id = ? AND member_id = ? AND channel_scope_id = ? AND period_key = ?
                """,
                (guild_id, member_id, channel_scope_id, period.cache_key),
            ).fetchone()
            hit_count = int(existing["hit_count"]) + 1 if existing else 1

            conn.execute(
                """
                INSERT INTO style_profile_cache (
                    guild_id, member_id, channel_scope_id, period_key,
                    member_name, period_label, is_fixed_period, profile_json,
                    scanned_channels, discord_message_count, capture_message_count,
                    hit_count, created_at, last_used_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (guild_id, member_id, channel_scope_id, period_key)
                DO UPDATE SET
                    member_name = excluded.member_name,
                    period_label = excluded.period_label,
                    is_fixed_period = excluded.is_fixed_period,
                    profile_json = excluded.profile_json,
                    scanned_channels = excluded.scanned_channels,
                    discord_message_count = excluded.discord_message_count,
                    capture_message_count = excluded.capture_message_count,
                    hit_count = excluded.hit_count,
                    created_at = excluded.created_at,
                    last_used_at = excluded.last_used_at
                """,
                (
                    guild_id,
                    member_id,
                    channel_scope_id,
                    period.cache_key,
                    member_name,
                    period.label,
                    1 if is_fixed else 0,
                    profile_json,
                    scanned_channels,
                    discord_message_count,
                    capture_message_count,
                    hit_count,
                    now_iso,
                    now_iso,
                ),
            )

        return CachedStyleEntry(
            guild_id=guild_id,
            member_id=member_id,
            member_name=member_name,
            channel_scope_id=channel_scope_id,
            period_key=period.cache_key,
            period_label=period.label,
            is_fixed_period=is_fixed,
            profile=profile,
            scanned_channels=scanned_channels,
            discord_message_count=discord_message_count,
            capture_message_count=capture_message_count,
            hit_count=hit_count,
            created_at=now,
            last_used_at=now,
        )

    def invalidate_member_cache(self, guild_id: int, member_id: int) -> int:
        """특정 구성원의 캐시된 말투 프로필을 모두 무효화한다(새 캡처 학습 반영용)."""
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM style_profile_cache WHERE guild_id = ? AND member_id = ?",
                (guild_id, member_id),
            )
            return cur.rowcount

    def get_popular_entries(self, guild_id: int, limit: int = 10) -> List[CachedStyleEntry]:
        """서버에서 가장 자주 요청된 인기 말투 캐시 목록을 반환한다."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM style_profile_cache
                WHERE guild_id = ?
                ORDER BY hit_count DESC, last_used_at DESC
                LIMIT ?
                """,
                (guild_id, limit),
            ).fetchall()

        entries: List[CachedStyleEntry] = []
        for row in rows:
            entries.append(
                CachedStyleEntry(
                    guild_id=int(row["guild_id"]),
                    member_id=int(row["member_id"]),
                    member_name=str(row["member_name"]),
                    channel_scope_id=int(row["channel_scope_id"]),
                    period_key=str(row["period_key"]),
                    period_label=str(row["period_label"]),
                    is_fixed_period=bool(row["is_fixed_period"]),
                    profile=StyleProfile.from_dict(json.loads(row["profile_json"])),
                    scanned_channels=int(row["scanned_channels"]),
                    discord_message_count=int(row["discord_message_count"]),
                    capture_message_count=int(row["capture_message_count"]),
                    hit_count=int(row["hit_count"]),
                    created_at=_iso_to_dt(row["created_at"]) or datetime.now(timezone.utc),
                    last_used_at=_iso_to_dt(row["last_used_at"]) or datetime.now(timezone.utc),
                )
            )
        return entries

    def save_capture_messages(
        self,
        *,
        guild_id: int,
        member_id: int,
        period: ActivityPeriod,
        utterances: Sequence[str],
        source_filename: str,
        uploaded_by: str,
        now_utc: Optional[datetime] = None,
    ) -> int:
        """캡처 이미지에서 추출한 발화를 저장하고 해당 구성원의 기존 캐시를 무효화한다."""
        cleaned = [u.strip() for u in utterances if u and u.strip()]
        if not cleaned:
            return 0

        now = now_utc.astimezone(timezone.utc) if now_utc else datetime.now(timezone.utc)
        now_iso = _dt_to_iso(now)
        start_iso = _dt_to_iso(period.start_utc)
        end_iso = _dt_to_iso(period.end_utc)

        with self._connect() as conn:
            # 동일 (guild, member, period_key)에 완전히 같은 문구가 이미 있으면 중복 저장 방지
            existing_rows = conn.execute(
                """
                SELECT content FROM capture_messages
                WHERE guild_id = ? AND member_id = ? AND period_key = ?
                """,
                (guild_id, member_id, period.cache_key),
            ).fetchall()
            existing_set = {str(r["content"]) for r in existing_rows}

            to_insert = []
            for text in cleaned:
                if text not in existing_set:
                    existing_set.add(text)
                    to_insert.append(
                        (
                            guild_id,
                            member_id,
                            period.cache_key,
                            period.label,
                            start_iso,
                            end_iso,
                            text,
                            source_filename,
                            uploaded_by,
                            now_iso,
                        )
                    )

            if to_insert:
                conn.executemany(
                    """
                    INSERT INTO capture_messages (
                        guild_id, member_id, period_key, period_label,
                        start_utc, end_utc, content, source_filename, uploaded_by, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    to_insert,
                )
                # 새 캡처가 추가되었으므로 해당 구성원의 기존 캐시 프로필은 무효화해 재분석 유도
                conn.execute(
                    "DELETE FROM style_profile_cache WHERE guild_id = ? AND member_id = ?",
                    (guild_id, member_id),
                )

            return len(to_insert)

    def get_capture_messages(
        self,
        *,
        guild_id: int,
        member_id: int,
        period: ActivityPeriod,
        limit: int = 300,
    ) -> List[CollectedMessage]:
        """요청한 활동시기와 겹치는 캡처 이미지 학습 발화를 조회한다."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT period_key, period_label, start_utc, end_utc, content, created_at
                FROM capture_messages
                WHERE guild_id = ? AND member_id = ?
                ORDER BY id ASC
                """,
                (guild_id, member_id),
            ).fetchall()

        matched: List[CollectedMessage] = []
        seen = set()
        for row in rows:
            row_start = _iso_to_dt(row["start_utc"])
            row_end = _iso_to_dt(row["end_utc"])
            if row["period_key"] == period.cache_key or period.overlaps(row_start, row_end):
                content = str(row["content"]).strip()
                if not content or content in seen:
                    continue
                seen.add(content)
                ref_dt = row_start or _iso_to_dt(row["created_at"]) or datetime.now(timezone.utc)
                matched.append(
                    CollectedMessage(
                        content=content,
                        created_at=ref_dt.astimezone(KST),
                        channel_name=f"캡처({row['period_label']})",
                    )
                )

        if len(matched) > limit:
            return matched[-limit:]
        return matched

    def count_capture_messages(self, guild_id: int, member_id: int) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM capture_messages WHERE guild_id = ? AND member_id = ?",
                (guild_id, member_id),
            ).fetchone()
            return int(row["cnt"]) if row else 0

    def get_scanned_attachment_ids(self, guild_id: int, member_id: int) -> set[int]:
        """특정 구성원 기준으로 이미 분석 완료한 갤러리/박제 첨부파일 ID 집합을 반환한다."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT attachment_id FROM scanned_gallery_images
                WHERE guild_id = ? AND member_id = ?
                """,
                (guild_id, member_id),
            ).fetchall()
            return {int(r["attachment_id"]) for r in rows}

    def mark_gallery_image_scanned(
        self,
        *,
        guild_id: int,
        member_id: int,
        attachment_id: int,
        channel_name: str,
        extracted_count: int = 0,
        now_utc: Optional[datetime] = None,
    ) -> None:
        """갤러리/박제 이미지를 해당 구성원 기준으로 분석 완료 처리한다(중복 스캔 방지)."""
        now = now_utc.astimezone(timezone.utc) if now_utc else datetime.now(timezone.utc)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO scanned_gallery_images (
                    guild_id, member_id, attachment_id, channel_name, extracted_count, scanned_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT (guild_id, member_id, attachment_id)
                DO UPDATE SET
                    extracted_count = excluded.extracted_count,
                    scanned_at = excluded.scanned_at
                """,
                (
                    guild_id,
                    member_id,
                    attachment_id,
                    channel_name,
                    extracted_count,
                    _dt_to_iso(now),
                ),
            )

    def add_lore(
        self,
        *,
        guild_id: int,
        content: str,
        added_by: str,
        target_member_id: Optional[int] = None,
        target_label: str = "",
        now_utc: Optional[datetime] = None,
    ) -> int:
        """서버 배경지식 메모를 추가하고 생성된 ID를 반환한다."""
        cleaned = content.strip()
        if not cleaned:
            raise ValueError("배경지식 내용이 비어 있습니다.")

        now = now_utc.astimezone(timezone.utc) if now_utc else datetime.now(timezone.utc)
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO server_lore (
                    guild_id, target_member_id, target_label, content, added_by, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    guild_id,
                    target_member_id,
                    target_label.strip(),
                    cleaned,
                    added_by,
                    _dt_to_iso(now),
                ),
            )
            return int(cur.lastrowid)

    def list_lore(self, guild_id: int) -> List[LoreEntry]:
        """서버에 등록된 모든 배경지식 목록을 반환한다."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM server_lore
                WHERE guild_id = ?
                ORDER BY id ASC
                """,
                (guild_id,),
            ).fetchall()

        return [
            LoreEntry(
                id=int(row["id"]),
                guild_id=int(row["guild_id"]),
                target_member_id=int(row["target_member_id"]) if row["target_member_id"] is not None else None,
                target_label=str(row["target_label"] or ""),
                content=str(row["content"]),
                added_by=str(row["added_by"]),
                created_at=_iso_to_dt(row["created_at"]) or datetime.now(timezone.utc),
            )
            for row in rows
        ]

    def delete_lore(self, guild_id: int, lore_id: int) -> bool:
        """특정 ID의 서버 배경지식을 삭제한다."""
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM server_lore WHERE guild_id = ? AND id = ?",
                (guild_id, lore_id),
            )
            return cur.rowcount > 0

    def get_lore_texts(
        self,
        *,
        guild_id: int,
        target_member_id: Optional[int] = None,
        extra_file_path: Optional[str] = None,
    ) -> List[str]:
        """프롬프트에 주입할 서버 배경지식 텍스트 목록(DB + 비공개 로컬 파일)을 반환한다."""
        lines: List[str] = []
        seen = set()

        # 1. 비공개 로컬 파일 (예: data/lore.txt) 로드
        if extra_file_path:
            lore_path = Path(extra_file_path)
            if lore_path.is_file():
                try:
                    for raw_line in lore_path.read_text(encoding="utf-8").splitlines():
                        item = raw_line.strip()
                        if not item or item.startswith("#"):
                            continue
                        if item not in seen:
                            seen.add(item)
                            lines.append(item)
                except OSError:
                    pass

        # 2. SQLite server_lore 로드 (현재 대화 대상 구성원 메모 우선 표시)
        entries = self.list_lore(guild_id)
        for entry in entries:
            prefix = ""
            if entry.target_label:
                if target_member_id is not None and entry.target_member_id == target_member_id:
                    prefix = f"[{entry.target_label} - 현재 말투 대상] "
                else:
                    prefix = f"[{entry.target_label}] "
            formatted = f"{prefix}{entry.content}".strip()
            if formatted not in seen:
                seen.add(formatted)
                lines.append(formatted)

        return lines
