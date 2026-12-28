"""핵심 모듈(활동시기 파서, 메시지 정제, 세션 관리, 프롬프트 구성) 단위 테스트."""

from __future__ import annotations

import unittest
from datetime import datetime, timezone
from types import SimpleNamespace

from collector import CollectedMessage, clean_message_content
from period_parser import KST, PeriodParseError, parse_activity_period
from session_manager import SessionManager
from style_engine import GeminiStyleEngine, StyleProfile, _extract_json_block, _select_representative_examples


class TestPeriodParser(unittest.TestCase):
    def setUp(self) -> None:
        self.now_kst = datetime(2026, 12, 28, 17, 30, 0, tzinfo=KST)

    def test_all_period(self) -> None:
        p = parse_activity_period("전체", now_kst=self.now_kst)
        self.assertEqual(p.label, "전체 기간")
        self.assertIsNone(p.start_utc)
        self.assertIsNone(p.end_utc)

    def test_single_year(self) -> None:
        p = parse_activity_period("2024년", now_kst=self.now_kst)
        self.assertEqual(p.label, "2024년")
        self.assertEqual(p.start_utc, datetime(2023, 12, 31, 15, 0, 0, tzinfo=timezone.utc))
        self.assertEqual(p.end_utc, datetime(2024, 12, 31, 15, 0, 0, tzinfo=timezone.utc))

    def test_year_month(self) -> None:
        p = parse_activity_period("2024-03", now_kst=self.now_kst)
        self.assertEqual(p.label, "2024-03")
        self.assertEqual(p.start_utc.astimezone(KST), datetime(2024, 3, 1, 0, 0, tzinfo=KST))
        self.assertEqual(p.end_utc.astimezone(KST), datetime(2024, 4, 1, 0, 0, tzinfo=KST))

    def test_half_and_quarter(self) -> None:
        h1 = parse_activity_period("2024 상반기", now_kst=self.now_kst)
        self.assertEqual(h1.start_utc.astimezone(KST), datetime(2024, 1, 1, 0, 0, tzinfo=KST))
        self.assertEqual(h1.end_utc.astimezone(KST), datetime(2024, 7, 1, 0, 0, tzinfo=KST))

        q3 = parse_activity_period("2024Q3", now_kst=self.now_kst)
        self.assertEqual(q3.label, "2024년 3분기")
        self.assertEqual(q3.start_utc.astimezone(KST), datetime(2024, 7, 1, 0, 0, tzinfo=KST))
        self.assertEqual(q3.end_utc.astimezone(KST), datetime(2024, 10, 1, 0, 0, tzinfo=KST))

    def test_range_and_open_end(self) -> None:
        r = parse_activity_period("2024-01 ~ 2024-06", now_kst=self.now_kst)
        self.assertEqual(r.label, "2024-01 ~ 2024-06")
        self.assertEqual(r.start_utc.astimezone(KST), datetime(2024, 1, 1, 0, 0, tzinfo=KST))
        self.assertEqual(r.end_utc.astimezone(KST), datetime(2024, 7, 1, 0, 0, tzinfo=KST))

        r_now = parse_activity_period("2026-06 ~ 현재", now_kst=self.now_kst)
        self.assertEqual(r_now.label, "2026-06 ~ 현재")
        self.assertEqual(r_now.end_utc.astimezone(KST), self.now_kst)

    def test_recent_relative(self) -> None:
        p = parse_activity_period("최근 3개월", now_kst=self.now_kst)
        self.assertEqual(p.label, "최근 3개월")
        self.assertEqual(p.start_utc.astimezone(KST), datetime(2026, 9, 28, 17, 30, 0, tzinfo=KST))
        self.assertEqual(p.end_utc.astimezone(KST), self.now_kst)

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(PeriodParseError):
            parse_activity_period("이상한문자열", now_kst=self.now_kst)
        with self.assertRaises(PeriodParseError):
            parse_activity_period("2024-06 ~ 2024-01", now_kst=self.now_kst)
        with self.assertRaises(PeriodParseError):
            parse_activity_period("2024-13", now_kst=self.now_kst)


class TestCollectorCleaning(unittest.TestCase):
    def test_clean_message_preserves_style_and_resolves_mentions(self) -> None:
        fake_msg = SimpleNamespace(
            content="야 <@123> 오늘 겜 ㄱㄱ?? <:pepe_happy:99999> ㅋㅋㅋ",
            mentions=[SimpleNamespace(id=123, display_name="철수")],
            role_mentions=[],
            channel_mentions=[],
        )
        cleaned = clean_message_content(fake_msg)
        self.assertEqual(cleaned, "야 @철수 오늘 겜 ㄱㄱ?? :pepe_happy: ㅋㅋㅋ")

    def test_url_only_message_is_filtered(self) -> None:
        fake_msg = SimpleNamespace(
            content="https://example.com/test",
            mentions=[],
            role_mentions=[],
            channel_mentions=[],
        )
        self.assertIsNone(clean_message_content(fake_msg))


class TestSessionAndStyleHelpers(unittest.TestCase):
    def test_session_lifecycle_and_history_cap(self) -> None:
        mgr = SessionManager(max_history=4)
        profile = StyleProfile(
            member_name="민수",
            period_label="2024년",
            sample_count=50,
            summary="짧고 유쾌한 반말",
            speech_level="반말",
            sentence_patterns="짧은 문장",
            frequent_expressions=["ㅋㅋㅋ", "ㅇㅇ"],
            tone_and_vibe="장난스러움",
            topics_of_era="게임",
            imitation_rules=["반말 사용"],
            few_shot_examples=["ㅇㅇ 지금 감ㅋㅋ"],
        )

        session = mgr.start(
            channel_id=100,
            guild_id=1,
            target_member_id=2,
            target_member_name="민수",
            started_by_name="영희",
            profile=profile,
        )
        self.assertIs(mgr.get(100), session)

        for i in range(5):
            session.add_exchange("영희", f"안녕 {i}", f"어 {i}ㅋㅋ")

        self.assertEqual(session.reply_count, 5)
        self.assertEqual(len(session.get_history_snapshot()), 4)
        self.assertEqual(session.get_history_snapshot()[0].text, "[영희]: 안녕 3")

        stopped = mgr.stop(100)
        self.assertIs(stopped, session)
        self.assertIsNone(mgr.get(100))

    def test_extract_json_block_and_examples(self) -> None:
        parsed = _extract_json_block('```json\n{"summary": "테스트"}\n```')
        self.assertEqual(parsed["summary"], "테스트")

        msgs = [
            CollectedMessage(content=f"메시지 번호 {i} 입니다ㅋㅋ", created_at=datetime(2024, 1, 1, tzinfo=KST), channel_name="general")
            for i in range(60)
        ]
        selected = _select_representative_examples(msgs, max_examples=20)
        self.assertEqual(len(selected), 20)

    def test_system_instruction_contains_profile_and_examples(self) -> None:
        engine = GeminiStyleEngine(api_key="dummy-key-for-unit-test")
        profile = StyleProfile(
            member_name="민수",
            period_label="2024-03",
            sample_count=20,
            summary="반말 위주에 ㅋㅋㅋ를 자주 씀",
            speech_level="반말",
            sentence_patterns="짧게 끊어침",
            frequent_expressions=["ㅋㅋㅋ", "ㄹㅇ"],
            tone_and_vibe="하이텐션",
            topics_of_era="발로란트",
            imitation_rules=["반말을 유지할 것"],
            few_shot_examples=["ㄹㅇ 오늘 개꿀잼이었음ㅋㅋ"],
        )
        prompt = engine.build_system_instruction(profile)
        self.assertIn("민수", prompt)
        self.assertIn("2024-03", prompt)
        self.assertIn("ㄹㅇ 오늘 개꿀잼이었음ㅋㅋ", prompt)


if __name__ == "__main__":
    unittest.main()
