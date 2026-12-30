# AI 작업 큐 (Claude Code + Antigravity + GitHub Issues)

이슈에 할 일을 적고 `ready` 라벨을 붙이면 한 AI가 작업하고, 검사를 통과하면 다른 AI가 검토한 뒤 PR을 만든다. 병합은 회원이 한다.

## 사용법
1. **Issues → New issue → AI 작업**에 할 일을 적는다.
2. Antigravity에 맡기려면 `antigravity` 라벨을 붙인다. 없으면 Claude Code가 맡는다.
3. 마지막에 `ready` 라벨을 붙인다. 이것이 실행 승인이다.
4. 텔레그램 알림을 받으면 PR의 작업 요약과 검토를 읽고 병합하거나 닫는다.

| 라벨 | 뜻 |
|---|---|
| `ready` | 실행 승인, 대기 중 |
| `running` | 작업 중 |
| `review` | PR이 만들어짐, 회원 확인 필요 |
| `blocked` | 멈춤. 이슈 댓글에서 이유를 보고 고친 뒤 `ready`를 다시 붙인다 |

## 처음 한 번 설정
1. **Settings → Secrets and variables → Actions → New repository secret**에 등록한다. 키는 채팅이나 이슈에 쓰지 않는다.
   - `CLAUDE_KEY`: PC 터미널에서 `claude setup-token`으로 만든 구독 토큰, 또는 Claude Console의 API 키(사용한 만큼 따로 과금)
   - `GEMINI_API_KEY`: Google AI Studio에서 만든 키
2. **Settings → Actions → General → Workflow permissions**에서 **Allow GitHub Actions to create and approve pull requests**를 켠다.

키가 하나뿐이면 그 AI의 작업만 되고, PR에 "검토하지 못했습니다"가 표시된다.

## 규칙
- 회원이 직접 쓴 이슈만 실행한다. 다른 사람의 이슈는 승인 뒤에 내용이 바뀔 수 있어 `ready`를 붙여도 무시한다. 댓글은 AI에 전달하지 않는다.
- 한 번에 하나, 하루 5건까지. 평일 08:50~15:40에는 시작하지 않는다. 기다리던 이슈는 16:17, 18:17, 20:17, 22:17에 하나씩 확인한다(GitHub 사정으로 늦어질 수 있음).
- AI에는 저장소 쓰기 권한과 한투, DART, 텔레그램 키를 주지 않는다.
- 자동매매 코드와 그 코드가 불러 쓰는 파일, `data/`, 규칙 문서, 워크플로를 바꾸면 거절한다. 목록은 `scripts/agent_queue.py`의 `PROTECTED`에 있다. 테스트를 지우거나 이름을 바꿔도 거절한다.
- 자동 병합은 없다.

## 한계
- 검사와 AI 검토를 통과해도 틀릴 수 있다. PR은 직접 확인한다.
- Antigravity 설치 프로그램은 버전을 고정할 수 없어, 새 버전에서 동작이 달라질 수 있다.
- AI가 자기 키를 볼 수 있다. 결과에 키가 그대로 들어 있으면 버리지만, 두 키 모두 사용 한도를 걸어 두는 것이 안전하다.
- `running`에 오래 멈춰 있으면 그 라벨을 떼고 `ready`를 다시 붙인다.
