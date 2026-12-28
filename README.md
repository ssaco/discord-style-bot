# 디스코드 구성원 말투 학습 & 대화 봇

디스코드 서버 구성원의 특정 활동시기 메시지를 실시간으로 수집·분석해, 그 당시 말투로 자연스럽게 대화하는 디스코드 봇입니다.

## 주요 기능

- **`/시작 구성원:<유저> 활동시기:<기간> [채널:<선택>]`**
  - 선택한 구성원의 지정된 활동시기 메시지를 서버 채널에서 실시간 수집합니다.
  - Google Gemini API로 당시 말투(반말/존댓말, 어미, 초성, 추임새, 문장 길이, 텐션 등)를 분석합니다.
  - 분석이 끝나면 해당 채널에 입력되는 메시지에 그 말투로 자동 대답합니다.
- **`/중단`**
  - 현재 채널에서 진행 중인 말투 대화를 종료합니다.
- **`/상태`**
  - 현재 채널에서 누구의 어느 시기 말투로 대화 중인지 확인합니다.

### 지원하는 `활동시기` 입력 예시
- 연도: `2024`, `2024년`
- 반기/분기: `2024 상반기`, `2024 하반기`, `2024 1분기`, `2024Q3`
- 연-월: `2024-03`, `2024.03`, `2024년 3월`
- 특정 날짜: `2024-03-15`
- 기간 범위: `2024-01 ~ 2024-06`, `2024-01-01 ~ 2024-03-31`, `2024-06 ~ 현재`
- 최근 기간: `최근 30일`, `최근 2주`, `최근 3개월`, `최근 1년`
- 전체 기간: `전체`

---

## 설치 및 실행 방법

### 1. 디스코드 봇 생성 및 권한 설정
1. [Discord Developer Portal](https://discord.com/developers/applications)에서 새 Application을 생성합니다.
2. **Bot** 탭에서 봇을 생성하고 **Token**을 복사합니다.
3. **Bot -> Privileged Gateway Intents**에서 아래 두 옵션을 반드시 활성화합니다.
   - **SERVER MEMBERS INTENT** (켬)
   - **MESSAGE CONTENT INTENT** (켬 — 과거 메시지 수집 및 실시간 대화에 필수)
4. **OAuth2 -> URL Generator**에서 아래 권한을 체크해 생성된 링크로 서버에 봇을 초대합니다.
   - Scopes: `bot`, `applications.commands`
   - Bot Permissions: `View Channels`, `Send Messages`, `Read Message History`, `Embed Links`

### 2. Gemini API 키 발급
1. [Google AI Studio](https://aistudio.google.com/apikey)에서 무료 API 키를 발급받습니다.

### 3. 환경 설정
`.env.example` 파일을 복사해 `.env` 파일을 만들고 키를 입력합니다.

```powershell
Copy-Item .env.example .env
```

`.env` 파일 예시:
```env
DISCORD_BOT_TOKEN=실제_디스코드_봇_토큰
GEMINI_API_KEY=실제_제미나이_API_키
GEMINI_MODEL=gemini-2.5-flash
# 테스트 서버 ID를 넣으면 슬래시 명령어가 즉시 반영됩니다 (선택)
GUILD_ID=
```

### 4. 가상환경 및 패키지 설치 / 실행

```powershell
# 가상환경 생성 (최초 1회)
py -3.9 -m venv .venv

# 패키지 설치
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 봇 실행
.\.venv\Scripts\python.exe bot.py
```

---

## 파일 구조

- `bot.py` — 디스코드 봇 진입점, `/시작` · `/중단` · `/상태` 슬래시 명령어 및 채널 대화 처리
- `period_parser.py` — 다양한 한국어/날짜 활동시기 문자열 파서
- `collector.py` — 디스코드 채널 기록 실시간 수집 및 메시지 정제
- `style_engine.py` — Gemini API 기반 말투 분석 및 페르소나 대화 엔진
- `session_manager.py` — 채널별 활성 대화 세션 및 히스토리 관리
- `config.py` — `.env` 환경변수 로드
- `tests/test_bot_core.py` — 활동시기 파서, 메시지 정제, 세션 관리 단위 테스트
