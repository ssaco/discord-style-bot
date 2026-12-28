"""디스코드 서버 채널에서 대상 구성원의 활동시기 메시지를 실시간 수집하는 모듈."""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Awaitable, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

import discord

from period_parser import ActivityPeriod, KST

logger = logging.getLogger(__name__)

URL_ONLY_RE = re.compile(r"^(?:https?://\S+\s*)+$")
CUSTOM_EMOJI_RE = re.compile(r"<a?:([a-zA-Z0-9_]+):\d+>")
CHANNEL_MENTION_RE = re.compile(r"<#(\d+)>")
ROLE_MENTION_RE = re.compile(r"<@&(\d+)>")
USER_MENTION_RE = re.compile(r"<@!?(\d+)>")
WHITESPACE_RE = re.compile(r"[ \t]+")
CHANNEL_NAME_NORM_RE = re.compile(r"[\s\-_]+")

MAX_GALLERY_IMAGE_BYTES = 10 * 1024 * 1024
SUPPORTED_IMAGE_MIMES = {"image/png", "image/jpeg", "image/webp", "image/gif"}
IMAGE_EXT_MIME_MAP = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}


def resolve_image_mime(attachment: discord.Attachment) -> Optional[str]:
    """첨부파일이 지원되는 이미지 형식인지 확인하고 MIME 타입을 반환한다."""
    ct = (attachment.content_type or "").split(";")[0].strip().lower()
    if ct in SUPPORTED_IMAGE_MIMES:
        return ct
    filename = (attachment.filename or "").lower()
    for ext, mime in IMAGE_EXT_MIME_MAP.items():
        if filename.endswith(ext):
            return mime
    return None


def is_gallery_channel_name(channel_name: str, keywords: Sequence[str]) -> bool:
    """채널 이름이 박제·상태메시지 갤러리 등 캡처 아카이브 채널인지 판별한다."""
    normalized = CHANNEL_NAME_NORM_RE.sub("", (channel_name or "").lower())
    if not normalized:
        return False
    for kw in keywords:
        norm_kw = CHANNEL_NAME_NORM_RE.sub("", (kw or "").lower())
        if norm_kw and norm_kw in normalized:
            return True
    return False


@dataclass(frozen=True)
class GalleryImageCandidate:
    """박제/상태메시지 갤러리 채널에서 발견한 이미지 첨부파일 후보."""

    attachment: discord.Attachment
    mime_type: str
    channel_name: str
    message_id: int
    created_at_utc: datetime
    context_hint: str = ""


@dataclass(frozen=True)
class GalleryImageCollection:
    """갤러리 채널 이미지 탐색 결과."""

    images: List[GalleryImageCandidate]
    matched_channel_names: List[str]
    skipped_already_scanned: int


@dataclass(frozen=True)
class CollectedMessage:
    """수집 및 정제된 단일 메시지."""

    content: str
    created_at: datetime
    channel_name: str


@dataclass(frozen=True)
class CollectionResult:
    """메시지 수집 결과 요약."""

    messages: List[CollectedMessage]
    scanned_channels: int
    skipped_channels: int
    total_messages_scanned: int


ProgressCallback = Callable[[str], Awaitable[None]]


def clean_message_content(message: discord.Message) -> Optional[str]:
    """말투 특징은 유지하면서 ID·순수 링크 등 불필요한 노이즈만 정리한다."""
    text = (message.content or "").strip()
    if not text:
        return None

    # 순수 URL만 있는 메시지(링크 공유 등)는 말투 분석에 도움이 되지 않으므로 제외
    if URL_ONLY_RE.fullmatch(text):
        return None

    # 커스텀 이모지를 <:name:id> -> :name: 형태로 가독화
    text = CUSTOM_EMOJI_RE.sub(r":\1:", text)

    # 멘션을 실제 표시 이름으로 치환
    mention_map = {str(u.id): u.display_name for u in message.mentions}
    text = USER_MENTION_RE.sub(lambda m: f"@{mention_map.get(m.group(1), '멤버')}", text)

    role_map = {str(r.id): r.name for r in message.role_mentions}
    text = ROLE_MENTION_RE.sub(lambda m: f"@{role_map.get(m.group(1), '역할')}", text)

    channel_map = {str(c.id): c.name for c in message.channel_mentions}
    text = CHANNEL_MENTION_RE.sub(lambda m: f"#{channel_map.get(m.group(1), '채널')}", text)

    # 줄바꿈은 말투 습관이므로 보존하고, 연속 공백만 살짝 정리
    lines = [WHITESPACE_RE.sub(" ", line).strip() for line in text.splitlines()]
    text = "\n".join(line for line in lines if line)

    if not text:
        return None

    # 지나치게 긴 복붙/공지성 장문은 말투 왜곡 방지를 위해 앞부분만 사용
    if len(text) > 300:
        text = text[:300] + "..."

    return text


def _order_channels(
    channels: List[discord.TextChannel],
    current_channel_id: Optional[int],
) -> List[discord.TextChannel]:
    """현재 명령어를 실행한 채널을 우선 탐색하고, 나머지는 최근 활동 순으로 정렬."""
    def sort_key(ch: discord.TextChannel):
        is_current = 0 if ch.id == current_channel_id else 1
        last_id = ch.last_message_id or 0
        return (is_current, -last_id)

    return sorted(channels, key=sort_key)


def _sample_evenly(messages: List[CollectedMessage], max_count: int) -> List[CollectedMessage]:
    """수집된 메시지를 시간순으로 정렬한 뒤 고르게 샘플링한다."""
    ordered = sorted(messages, key=lambda item: item.created_at)
    if len(ordered) <= max_count:
        return ordered

    step = (len(ordered) - 1) / (max_count - 1)
    indices = [round(i * step) for i in range(max_count)]
    seen = set()
    sampled: List[CollectedMessage] = []
    for idx in indices:
        if idx not in seen:
            seen.add(idx)
            sampled.append(ordered[idx])
    return sampled


async def collect_member_messages(
    guild: discord.Guild,
    member: discord.Member,
    period: ActivityPeriod,
    *,
    target_channel: Optional[discord.TextChannel] = None,
    current_channel_id: Optional[int] = None,
    max_collected: int = 1000,
    max_scan_per_channel: int = 10000,
    progress_callback: Optional[ProgressCallback] = None,
) -> CollectionResult:
    """지정한 구성원의 활동시기 메시지를 서버 채널에서 실시간 수집한다.

    여러 채널이 있을 때는 1차로 채널별 고르게 수집한 뒤, 목표 개수에 못 미치면
    메시지가 더 남아 있는 활발한 채널에서 2차 추가 수집을 이어가 목표 개수까지 채운다.
    """
    me = guild.me
    if me is None:
        raise RuntimeError("서버 내 봇 멤버 정보를 확인할 수 없습니다.")

    if target_channel is not None:
        candidate_channels = [target_channel]
    else:
        candidate_channels = _order_channels(list(guild.text_channels), current_channel_id)

    readable_channels: List[discord.TextChannel] = []
    skipped_channels = 0
    for ch in candidate_channels:
        perms = ch.permissions_for(me)
        if perms.view_channel and perms.read_message_history:
            readable_channels.append(ch)
        else:
            skipped_channels += 1

    if not readable_channels:
        return CollectionResult(
            messages=[],
            scanned_channels=0,
            skipped_channels=skipped_channels,
            total_messages_scanned=0,
        )

    # 1차 탐색: 여러 채널에서 고르게 수집하되, 활발한 채널은 2차에서 이어서 수집할 수 있도록 커서 보관
    per_channel_target = max_collected
    if len(readable_channels) > 1:
        per_channel_target = max(200, min(max_collected, (max_collected * 2) // len(readable_channels) + 80))

    collected: List[CollectedMessage] = []
    scanned_channels = 0
    total_scanned = 0
    last_progress_ts = 0.0

    # (channel, remaining_scan_budget, next_before_utc, last_text)
    continuations: List[Tuple[discord.TextChannel, int, datetime, Optional[str]]] = []

    async def notify(force: bool = False, phase: str = "", ch_idx: int = 0, ch_total: int = 0) -> None:
        nonlocal last_progress_ts
        if not progress_callback:
            return
        now_ts = time.monotonic()
        if not force and (now_ts - last_progress_ts) < 2.5:
            return
        last_progress_ts = now_ts
        await progress_callback(
            f"🔍 **{member.display_name}**님의 `{period.label}` 말투 데이터를 수집 중... {phase}"
            f"({ch_idx}/{ch_total} 채널, 현재 **{len(collected):,}/{max_collected:,}개** 발견)"
        )

    for idx, channel in enumerate(readable_channels, start=1):
        if len(collected) >= max_collected:
            break

        await notify(force=(idx == 1), ch_idx=idx, ch_total=len(readable_channels))

        channel_found = 0
        channel_scanned = 0
        last_text: Optional[str] = None
        last_seen_created_at: Optional[datetime] = None
        hit_soft_cap = False
        scanned_channels += 1

        try:
            async for msg in channel.history(
                limit=max_scan_per_channel,
                after=period.after_utc,
                before=period.before_utc,
                oldest_first=False,
            ):
                total_scanned += 1
                channel_scanned += 1
                last_seen_created_at = msg.created_at

                if channel_scanned % 1000 == 0:
                    await notify(ch_idx=idx, ch_total=len(readable_channels))

                if msg.author.id != member.id:
                    continue

                cleaned = clean_message_content(msg)
                if not cleaned:
                    continue

                # 같은 문구 도배 연속 중복 제거
                if cleaned == last_text:
                    continue
                last_text = cleaned

                collected.append(
                    CollectedMessage(
                        content=cleaned,
                        created_at=msg.created_at.astimezone(KST),
                        channel_name=channel.name,
                    )
                )
                channel_found += 1

                if len(collected) >= max_collected:
                    break
                if channel_found >= per_channel_target:
                    hit_soft_cap = True
                    break
        except discord.Forbidden:
            skipped_channels += 1
            logger.warning("채널 #%s 읽기 권한 부족으로 건너뜀", channel.name)
        except discord.HTTPException as exc:
            logger.warning("채널 #%s 기록 조회 중 HTTP 오류: %s", channel.name, exc)

        remaining_budget = max_scan_per_channel - channel_scanned
        if hit_soft_cap and remaining_budget > 0 and last_seen_created_at is not None:
            continuations.append((channel, remaining_budget, last_seen_created_at, last_text))

    # 2차 추가 수집: 1차에서 목표치를 못 채웠고, 더 읽을 메시지가 남은 활발한 채널이 있다면 이어서 수집
    if len(collected) < max_collected and continuations:
        for idx, (channel, remaining_budget, before_cursor, last_text) in enumerate(continuations, start=1):
            if len(collected) >= max_collected:
                break

            await notify(force=True, phase="[활발한 채널 추가 수집] ", ch_idx=idx, ch_total=len(continuations))
            channel_scanned = 0
            try:
                async for msg in channel.history(
                    limit=remaining_budget,
                    after=period.after_utc,
                    before=before_cursor,
                    oldest_first=False,
                ):
                    total_scanned += 1
                    channel_scanned += 1

                    if channel_scanned % 1000 == 0:
                        await notify(phase="[활발한 채널 추가 수집] ", ch_idx=idx, ch_total=len(continuations))

                    if msg.author.id != member.id:
                        continue

                    cleaned = clean_message_content(msg)
                    if not cleaned:
                        continue

                    if cleaned == last_text:
                        continue
                    last_text = cleaned

                    collected.append(
                        CollectedMessage(
                            content=cleaned,
                            created_at=msg.created_at.astimezone(KST),
                            channel_name=channel.name,
                        )
                    )
                    if len(collected) >= max_collected:
                        break
            except (discord.Forbidden, discord.HTTPException) as exc:
                logger.warning("채널 #%s 2차 수집 중 오류: %s", channel.name, exc)

    final_messages = _sample_evenly(collected, max_collected)
    return CollectionResult(
        messages=final_messages,
        scanned_channels=scanned_channels,
        skipped_channels=skipped_channels,
        total_messages_scanned=total_scanned,
    )


async def collect_gallery_images(
    guild: discord.Guild,
    period: ActivityPeriod,
    *,
    keywords: Sequence[str],
    target_channel: Optional[Union[discord.TextChannel, discord.ForumChannel, discord.Thread]] = None,
    skip_attachment_ids: Optional[Set[int]] = None,
    max_images: int = 30,
    max_scan_per_channel: int = 400,
) -> GalleryImageCollection:
    """박제·상태메시지 갤러리 등 캡처 채널(텍스트/포럼/스레드 포함)에서 미스캔 이미지를 수집한다."""
    me = guild.me
    if me is None or max_images <= 0:
        return GalleryImageCollection(images=[], matched_channel_names=[], skipped_already_scanned=0)

    skip_ids = skip_attachment_ids or set()
    matched_text_channels: List[discord.TextChannel] = []
    matched_forums: List[discord.ForumChannel] = []
    matched_threads: List[discord.Thread] = []

    if target_channel is not None:
        if isinstance(target_channel, discord.ForumChannel):
            matched_forums.append(target_channel)
        elif isinstance(target_channel, discord.Thread):
            matched_threads.append(target_channel)
        elif isinstance(target_channel, discord.TextChannel):
            matched_text_channels.append(target_channel)
    else:
        for ch in guild.text_channels:
            if is_gallery_channel_name(ch.name, keywords):
                perms = ch.permissions_for(me)
                if perms.view_channel and perms.read_message_history:
                    matched_text_channels.append(ch)
        for forum in getattr(guild, "forums", []):
            if is_gallery_channel_name(forum.name, keywords):
                perms = forum.permissions_for(me)
                if perms.view_channel and perms.read_message_history:
                    matched_forums.append(forum)

    matched_names: List[str] = [
        *[ch.name for ch in matched_text_channels],
        *[f.name for f in matched_forums],
        *[t.name for t in matched_threads],
    ]
    if not matched_names:
        return GalleryImageCollection(images=[], matched_channel_names=[], skipped_already_scanned=0)

    candidates: List[GalleryImageCandidate] = []
    skipped_scanned = 0
    seen_attachment_ids: Set[int] = set()

    async def scan_history_source(
        source: Union[discord.TextChannel, discord.Thread],
        display_channel_name: str,
        thread_title: str = "",
        scan_limit: int = max_scan_per_channel,
    ) -> None:
        nonlocal skipped_scanned
        if len(candidates) >= max_images:
            return
        try:
            async for msg in source.history(
                limit=scan_limit,
                after=period.after_utc,
                before=period.before_utc,
                oldest_first=False,
            ):
                if not msg.attachments:
                    continue
                caption = (msg.content or "").strip().replace("\n", " ")[:120]
                hint_parts = []
                if thread_title:
                    hint_parts.append(f"게시글 제목: {thread_title}")
                if caption:
                    hint_parts.append(f"함께 적힌 글: {caption}")
                context_hint = " / ".join(hint_parts)

                for att in msg.attachments:
                    if att.id in seen_attachment_ids:
                        continue
                    seen_attachment_ids.add(att.id)

                    mime = resolve_image_mime(att)
                    if mime is None or att.size > MAX_GALLERY_IMAGE_BYTES:
                        continue
                    if att.id in skip_ids:
                        skipped_scanned += 1
                        continue

                    candidates.append(
                        GalleryImageCandidate(
                            attachment=att,
                            mime_type=mime,
                            channel_name=display_channel_name,
                            message_id=msg.id,
                            created_at_utc=msg.created_at.astimezone(timezone.utc),
                            context_hint=context_hint,
                        )
                    )
                    if len(candidates) >= max_images:
                        return
        except (discord.Forbidden, discord.HTTPException) as exc:
            logger.warning("갤러리 채널 #%s 이미지 탐색 중 오류: %s", display_channel_name, exc)

    # 1. 텍스트 채널 + 하위 스레드 탐색
    for ch in matched_text_channels:
        if len(candidates) >= max_images:
            break
        await scan_history_source(ch, ch.name)
        for th in list(ch.threads):
            if len(candidates) >= max_images:
                break
            await scan_history_source(th, f"{ch.name}/{th.name}", thread_title=th.name, scan_limit=100)

    # 2. 포럼 / 갤러리 채널 (활성 스레드 + 보관된 스레드 탐색)
    for forum in matched_forums:
        if len(candidates) >= max_images:
            break
        seen_thread_ids: Set[int] = set()
        for th in list(forum.threads):
            if len(candidates) >= max_images:
                break
            seen_thread_ids.add(th.id)
            await scan_history_source(th, forum.name, thread_title=th.name, scan_limit=80)

        if len(candidates) < max_images:
            try:
                async for th in forum.archived_threads(limit=100):
                    if len(candidates) >= max_images:
                        break
                    if th.id in seen_thread_ids:
                        continue
                    seen_thread_ids.add(th.id)
                    await scan_history_source(th, forum.name, thread_title=th.name, scan_limit=80)
            except (discord.Forbidden, discord.HTTPException) as exc:
                logger.warning("포럼 #%s 보관 스레드 탐색 중 오류: %s", forum.name, exc)

    # 3. 직접 지정된 스레드
    for th in matched_threads:
        if len(candidates) >= max_images:
            break
        await scan_history_source(th, th.name, thread_title=th.name)

    return GalleryImageCollection(
        images=candidates,
        matched_channel_names=matched_names,
        skipped_already_scanned=skipped_scanned,
    )
