# 화실 (atelier)

획 하나하나의 좌표, 폭, 색, 도구를 정해 그림을 그리는 에이전트 스킬입니다. 이미지 생성 모델을 쓰지 않습니다. 유화, 수채화, 과슈, 먹, 연필·펜·목탄 크로키, 파스텔을 다루며, 재료마다 칠하는 방식이 다릅니다. 사람과 물건은 3D로 자리와 빛을 먼저 읽고 그립니다. 원하면 그린 과정을 영상 두 편(캔버스만 담은 것, 해설을 붙인 것)으로 남깁니다.

An agent skill that paints stroke by stroke with its own brush engine and no image-generation model: oil, watercolor, gouache, ink, pencil, charcoal and pastel, each with its own way of building up strokes. Figures and objects are blocked in 3D first to read placement and light. It can also film the process from the recorded strokes. The skill's instructions are written in Korean.

## 설치

한 하네스에는 한 가지 방법으로만 설치하세요. 겹치면 같은 스킬이 두 번 보일 수 있습니다.

| 쓰는 곳 | 명령 |
|---|---|
| 공통 (Claude Code, Codex, Gemini CLI, Cursor 등) | `npx skills add 0-virus/atelier -g` |
| Claude Code 플러그인 | `/plugin install atelier --marketplace 0-virus/atelier` |
| Codex 플러그인 | `codex plugin marketplace add 0-virus/atelier`<br>`codex plugin add atelier@atelier-painting` |
| Gemini CLI | `gemini skills install https://github.com/0-virus/atelier.git --path skills/atelier` |

그런 다음 "비 오는 골목을 수채화로 그려 줘. 과정 영상도 만들어 줘"처럼 부탁합니다.

## 필요한 것

- Python 3.10 이상, 셸 명령을 실행하는 하네스, 이미지를 볼 수 있는 모델
- 첫 실행 때 인터넷 연결과 디스크 약 450MB. 패키지는 `~\AppData\Local\atelier`(Windows) 또는 `~/.cache/atelier`에 설치됩니다. 스킬을 지울 때 이 폴더도 지우면 됩니다.

Codex는 기본으로 네트워크와 작업 폴더 밖 쓰기를 막습니다. 처음 한 번 `setup.py` 실행을 승인하면, 그 뒤로는 샌드박스 안에서 돌아갑니다.

Windows에서 `did not find executable at ...python.exe`가 나오면 Codex의 샌드박스 계정이 사용자 폴더에 설치된 Python을 읽지 못하는 것입니다. `~/.codex/config.toml`의 `[features]`에 `prefer_mxc = true`를 넣거나, Python 실행을 승인하세요.

## 고치고 배포하기

스킬 본문은 `skills/atelier/` 한 벌뿐입니다. 나머지는 하네스가 읽는 안내 파일입니다.

| 파일 | 읽는 곳 |
|---|---|
| `plugin.json`, `.agents/plugins/marketplace.json` | Codex |
| `.claude-plugin/plugin.json`, `.claude-plugin/marketplace.json` | Claude Code |

배포할 때는 두 `plugin.json`의 `version`을 같이 올립니다. 서로 다르면 Actions 점검이 실패합니다.

## 라이선스

[MIT](LICENSE)
