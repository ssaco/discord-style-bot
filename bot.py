"""디스코드 서버 구성원 활동시기 말투 학습 & 대화 봇 메인 모듈."""

from __future__ import annotations

import logging
from typing import Optional

import discord
from discord import app_commands

from collector import clean_message_content, collect_member_messages
from config import BotConfig, load_config
from period_parser import PeriodParseError, parse_activity_period
from session_manager import SessionManager
from style_engine import GeminiStyleEngine, StyleEngineError

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("style-bot")


class StylePersonaBot(discord.Client):
    """구성원별·시기별 말투를 분석하고 대화하는 디스코드 봇."""

    def __init__(self, config: BotConfig) -> None:
        intents = discord.Intents.default()
        intents.message_content = True
        intents.members = True

        super().__init__(intents=intents)
        self.config = config
        self.tree = app_commands.CommandTree(self)
        self.engine = GeminiStyleEngine(
            api_key=config.gemini_api_key,
            model=config.gemini_model,
        )
        self.sessions = SessionManager(max_history=config.max_chat_history)

        self._register_commands()

    async def setup_hook(self) -> None:
        if self.config.guild_id:
            guild = discord.Object(id=self.config.guild_id)
            self.tree.copy_global_to(guild=guild)
            synced = await self.tree.sync(guild=guild)
            logger.info("길드(%s)에 슬래시 명령어 %d개 즉시 동기화 완료", self.config.guild_id, len(synced))
        else:
            synced = await self.tree.sync()
            logger.info("전역 슬래시 명령어 %d개 동기화 완료 (반영까지 최대 몇 분 소요 가능)", len(synced))

    async def on_ready(self) -> None:
        logger.info("봇 로그인 완료: %s (ID: %s) | 모델: %s", self.user, self.user.id if self.user else "-", self.engine.model)
        await self.change_presence(
            activity=discord.Activity(
                type=discord.ActivityType.listening,
                name="/시작 으로 말투 대화",
            )
        )

    def _register_commands(self) -> None:
        @self.tree.command(
            name="시작",
            description="서버 구성원의 특정 활동시기 말투를 분석해 이 채널에서 대화를 시작합니다.",
        )
        @app_commands.guild_only()
        @app_commands.describe(
            구성원="말투를 분석할 서버 구성원을 선택하세요.",
            활동시기="분석할 시기 (예: 2024, 2024-03, 2024-01 ~ 2024-06, 2024 상반기, 최근 3개월, 전체)",
            채널="(선택) 특정 채널의 메시지만 분석하고 싶을 때 지정하세요. 비우면 전체 채널을 탐색합니다.",
        )
        async def start_chat(
            interaction: discord.Interaction,
            구성원: discord.Member,
            활동시기: str,
            채널: Optional[discord.TextChannel] = None,
        ) -> None:
            if interaction.guild is None or interaction.channel is None:
                await interaction.response.send_message(
                    "이 명령어는 서버 텍스트 채널에서만 사용할 수 있어요.",
                    ephemeral=True,
                )
                return

            if 구성원.bot:
                await interaction.response.send_message(
                    "다른 봇의 말투는 분석할 수 없어요. 서버 구성원(사람)을 선택해 주세요!",
                    ephemeral=True,
                )
                return

            try:
                period = parse_activity_period(활동시기)
            except PeriodParseError as exc:
                await interaction.response.send_message(f"❌ {exc}", ephemeral=True)
                return

            channel_id = interaction.channel.id
            if self.sessions.is_starting(channel_id):
                await interaction.response.send_message(
                    "⏳ 이미 이 채널에서 말투를 분석하고 있어요. 잠시만 기다려 주세요!",
                    ephemeral=True,
                )
                return

            self.sessions.mark_starting(channel_id)
            await interaction.response.defer(thinking=True)

            try:
                async def update_status(text: str) -> None:
                    try:
                        await interaction.edit_original_response(content=text)
                    except discord.HTTPException:
                        pass

                await update_status(
                    f"🔍 **{구성원.display_name}**님의 `{period.label}` 메시지를 불러오고 있어요..."
                )

                collection = await collect_member_messages(
                    interaction.guild,
                    구성원,
                    period,
                    target_channel=채널,
                    current_channel_id=channel_id,
                    max_collected=self.config.max_collected_messages,
                    max_scan_per_channel=self.config.max_scan_per_channel,
                    progress_callback=update_status,
                )

                if not collection.messages:
                    scope_desc = f"`#{채널.name}` 채널" if 채널 else f"읽기 가능한 {collection.scanned_channels}개 채널"
                    await interaction.edit_original_response(
                        content=(
                            f"😢 **{구성원.display_name}**님의 `{period.label}` 기간 메시지를 찾지 못했어요.\n"
                            f"- 탐색 범위: {scope_desc} (총 {collection.total_messages_scanned:,}개 메시지 확인)\n"
                            "- 활동시기를 더 넓히거나(`전체`, `최근 6개월` 등), 봇의 채널 읽기/메시지 기록 보기 권한을 확인해 주세요."
                        )
                    )
                    return

                await update_status(
                    f"🧠 **{구성원.display_name}**님의 `{period.label}` 메시지 **{len(collection.messages)}개**를 수집했어요!\n"
                    "말투 특징을 분석하고 있습니다..."
                )

                profile = await self.engine.analyze_style(
                    member_name=구성원.display_name,
                    period_label=period.label,
                    messages=collection.messages,
                )

                replaced_prev = self.sessions.get(channel_id) is not None
                self.sessions.start(
                    channel_id=channel_id,
                    guild_id=interaction.guild.id,
                    target_member_id=구성원.id,
                    target_member_name=구성원.display_name,
                    started_by_name=interaction.user.display_name,
                    profile=profile,
                )

                embed = discord.Embed(
                    title=f"💬 {구성원.display_name} ({period.label}) 말투 대화 시작!",
                    description=profile.summary,
                    color=discord.Color.blurple(),
                )
                embed.set_thumbnail(url=구성원.display_avatar.url)
                embed.add_field(
                    name="📊 분석 데이터",
                    value=(
                        f"메시지 **{len(collection.messages)}개** 수집 "
                        f"({collection.scanned_channels}개 채널 탐색)"
                    ),
                    inline=False,
                )
                embed.add_field(name="🗣️ 말높임 / 호칭", value=profile.speech_level[:256], inline=True)
                embed.add_field(name="✨ 분위기 / 텐션", value=profile.tone_and_vibe[:256], inline=True)

                if profile.frequent_expressions:
                    expr_preview = ", ".join(f"`{e}`" for e in profile.frequent_expressions[:8])
                    embed.add_field(name="🏷️ 자주 쓰는 표현", value=expr_preview[:1024], inline=False)

                footer_parts = ["이제 이 채널에서 말을 걸면 해당 말투로 대답해요! 종료하려면 /중단 을 입력하세요."]
                if len(collection.messages) < 10:
                    footer_parts.insert(0, "⚠️ 수집된 메시지가 적어 말투 재현 정확도가 다소 낮을 수 있어요.")
                if replaced_prev:
                    footer_parts.insert(0, "ℹ️ 기존에 진행 중이던 대화를 새 말투로 전환했습니다.")
                embed.set_footer(text=" ".join(footer_parts))

                await interaction.edit_original_response(content=None, embed=embed)

            except StyleEngineError as exc:
                await interaction.edit_original_response(content=f"❌ {exc}")
            except Exception as exc:
                logger.exception("/시작 처리 중 예기치 못한 오류 발생")
                await interaction.edit_original_response(
                    content=f"❌ 말투 분석을 시작하는 중 오류가 발생했습니다: `{exc}`"
                )
            finally:
                self.sessions.unmark_starting(channel_id)

        @self.tree.command(
            name="중단",
            description="현재 채널에서 진행 중인 말투 대화를 중단합니다.",
        )
        @app_commands.guild_only()
        async def stop_chat(interaction: discord.Interaction) -> None:
            if interaction.channel is None:
                await interaction.response.send_message(
                    "서버 채널에서만 사용할 수 있는 명령어예요.",
                    ephemeral=True,
                )
                return

            stopped = self.sessions.stop(interaction.channel.id)
            if stopped is None:
                await interaction.response.send_message(
                    "현재 이 채널에서 진행 중인 말투 대화가 없어요.",
                    ephemeral=True,
                )
                return

            embed = discord.Embed(
                title="🛑 말투 대화가 중단되었어요",
                description=(
                    f"**{stopped.target_member_name}**님의 `{stopped.profile.period_label}` 말투 대화를 종료했습니다.\n"
                    f"총 **{stopped.reply_count}회** 대화를 주고받았어요."
                ),
                color=discord.Color.light_grey(),
            )
            embed.set_footer(text="다시 대화하려면 /시작 명령어를 사용해 주세요.")
            await interaction.response.send_message(embed=embed)

        @self.tree.command(
            name="상태",
            description="현재 채널에서 활성화된 말투 대화 정보를 확인합니다.",
        )
        @app_commands.guild_only()
        async def session_status(interaction: discord.Interaction) -> None:
            if interaction.channel is None:
                await interaction.response.send_message(
                    "서버 채널에서만 사용할 수 있는 명령어예요.",
                    ephemeral=True,
                )
                return

            session = self.sessions.get(interaction.channel.id)
            if session is None:
                await interaction.response.send_message(
                    "현재 이 채널에서 진행 중인 말투 대화가 없어요. `/시작`으로 시작해 보세요!",
                    ephemeral=True,
                )
                return

            embed = discord.Embed(
                title=f"📌 현재 대화 중: {session.target_member_name} ({session.profile.period_label})",
                description=session.profile.summary,
                color=discord.Color.green(),
            )
            embed.add_field(name="분석 메시지 수", value=f"{session.profile.sample_count}개", inline=True)
            embed.add_field(name="주고받은 응답", value=f"{session.reply_count}회", inline=True)
            embed.add_field(name="시작한 사람", value=session.started_by_name, inline=True)
            embed.set_footer(text="대화를 끝내려면 /중단 을 입력하세요.")
            await interaction.response.send_message(embed=embed, ephemeral=True)

    async def on_message(self, message: discord.Message) -> None:
        # 봇 자신의 메시지, 다른 봇, 웹훅, DM 메시지는 무시
        if message.author.bot or message.webhook_id is not None or message.guild is None:
            return

        session = self.sessions.get(message.channel.id)
        if session is None:
            return

        cleaned_text = clean_message_content(message)
        if not cleaned_text:
            return

        # 답장(Reply) 대상이 있으면 짧은 맥락 추가
        if message.reference and isinstance(message.reference.resolved, discord.Message):
            ref_msg = message.reference.resolved
            ref_preview = (ref_msg.content or "").strip().replace("\n", " ")[:80]
            if ref_preview:
                cleaned_text = f"(이전 메시지 '{ref_preview}'에 답장) {cleaned_text}"

        async with session.lock:
            # 락 대기 중 /중단 이나 새 /시작 으로 세션이 바뀌었으면 응답하지 않음
            if self.sessions.get(message.channel.id) is not session:
                return

            try:
                async with message.channel.typing():
                    reply = await self.engine.generate_reply(
                        profile=session.profile,
                        history=session.get_history_snapshot(),
                        speaker_name=message.author.display_name,
                        user_message=cleaned_text,
                    )

                # 응답 생성 도중 /중단 되었으면 전송 생략
                if self.sessions.get(message.channel.id) is not session:
                    return

                if len(reply) > 1950:
                    reply = reply[:1950] + "..."

                await message.channel.send(reply)
                session.add_exchange(message.author.display_name, cleaned_text, reply)

            except StyleEngineError as exc:
                logger.warning("응답 생성 실패: %s", exc)
                await message.channel.send(
                    f"⚠️ 응답을 만들지 못했어요: {exc}\n(계속 오류가 나면 `/중단` 후 다시 시도해 주세요.)"
                )
            except discord.HTTPException as exc:
                logger.warning("디스코드 메시지 전송 실패: %s", exc)


def main() -> None:
    config = load_config()
    bot = StylePersonaBot(config)
    bot.run(config.discord_token)


if __name__ == "__main__":
    main()
