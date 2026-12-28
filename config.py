"""봇 설정 및 환경변수 로드 모듈."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

from dotenv import load_dotenv


def _parse_int(name: str, default: int, minimum: int = 1) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
        return max(minimum, value)
    except ValueError:
        return default


def _parse_optional_int(name: str) -> Optional[int]:
    raw = os.getenv(name, "").strip()
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _parse_csv(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    items = tuple(part.strip() for part in raw.split(",") if part.strip())
    return items or default


DEFAULT_GALLERY_KEYWORDS = (
    "박제",
    "상태메시지",
    "상메",
    "갤러리",
    "캡처",
    "캡쳐",
    "어록",
    "명언",
    "스크린샷",
)


@dataclass(frozen=True)
class BotConfig:
    discord_token: str
    gemini_api_key: str
    gemini_model: str = "gemini-3.5-flash-lite"
    guild_id: Optional[int] = None
    max_collected_messages: int = 1000
    max_scan_per_channel: int = 10000
    max_analysis_messages: int = 800
    max_few_shot_examples: int = 100
    max_chat_history: int = 24
    cache_db_path: str = "data/bot_cache.db"
    lore_file_path: str = "data/lore.txt"
    open_period_cache_ttl_hours: int = 24
    gallery_channel_keywords: tuple[str, ...] = DEFAULT_GALLERY_KEYWORDS
    max_gallery_images_per_start: int = 15
    max_gallery_images_per_command: int = 30


def load_config() -> BotConfig:
    """`.env` 파일과 시스템 환경변수에서 설정을 불러온다."""
    load_dotenv()

    discord_token = os.getenv("DISCORD_BOT_TOKEN", "").strip()
    gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip()
    gemini_model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"

    missing = []
    if not discord_token or discord_token.startswith("여기에_"):
        missing.append("DISCORD_BOT_TOKEN")
    if not gemini_api_key or gemini_api_key.startswith("여기에_"):
        missing.append("GEMINI_API_KEY")

    if missing:
        raise ValueError(
            "필수 환경변수가 설정되지 않았습니다: "
            + ", ".join(missing)
            + "\n`.env.example`을 `.env`로 복사한 뒤 실제 키를 입력해 주세요."
        )

    return BotConfig(
        discord_token=discord_token,
        gemini_api_key=gemini_api_key,
        gemini_model=gemini_model,
        guild_id=_parse_optional_int("GUILD_ID"),
        max_collected_messages=_parse_int("MAX_COLLECTED_MESSAGES", 1000, minimum=10),
        max_scan_per_channel=_parse_int("MAX_SCAN_PER_CHANNEL", 10000, minimum=100),
        max_analysis_messages=_parse_int("MAX_ANALYSIS_MESSAGES", 800, minimum=20),
        max_few_shot_examples=_parse_int("MAX_FEW_SHOT_EXAMPLES", 100, minimum=10),
        max_chat_history=_parse_int("MAX_CHAT_HISTORY", 24, minimum=4),
        cache_db_path=os.getenv("CACHE_DB_PATH", "data/bot_cache.db").strip() or "data/bot_cache.db",
        lore_file_path=os.getenv("LORE_FILE_PATH", "data/lore.txt").strip() or "data/lore.txt",
        open_period_cache_ttl_hours=_parse_int("OPEN_PERIOD_CACHE_TTL_HOURS", 24, minimum=1),
        gallery_channel_keywords=_parse_csv("GALLERY_CHANNEL_KEYWORDS", DEFAULT_GALLERY_KEYWORDS),
        max_gallery_images_per_start=_parse_int("MAX_GALLERY_IMAGES_PER_START", 15, minimum=0),
        max_gallery_images_per_command=_parse_int("MAX_GALLERY_IMAGES_PER_COMMAND", 30, minimum=1),
    )
