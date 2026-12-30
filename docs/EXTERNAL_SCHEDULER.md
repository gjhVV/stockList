# 외부 스케줄러 연결 (cron-job.org)

GitHub 예약 실행은 몇 시간씩 늦어 장중 손절 점검을 보장하지 못합니다. 정해진 시각에 외부 서비스가 GitHub 작업을 직접 호출하게 합니다. GitHub 자체 예약은 백업으로 남겨 둡니다.

## 1. GitHub 토큰 만들기
1. GitHub → Settings → Developer settings → Personal access tokens → **Fine-grained tokens** → Generate new token
2. Repository access: **Only select repositories** → `stockList`만 선택
3. Repository permissions: **Actions → Read and write**만 추가 (Metadata 읽기는 자동 포함). 다른 권한은 주지 않습니다.
4. Expiration: 90일 이하 권장. 만료일을 달력에 적어 둡니다. 만료되면 호출이 401로 실패합니다.
5. 토큰은 cron-job.org에만 입력합니다. 저장소, 채팅, 메모에 붙여 넣지 않습니다.

이 토큰으로는 코드 수정이나 Secrets 조회를 할 수 없습니다. 다만 유출되면 다른 사람이 이 저장소의 작업을 실행하거나 중지할 수 있으니, 의심되면 GitHub에서 바로 Revoke 하세요.

## 2. cron-job.org 작업 4개 만들기
모든 작업의 공통 설정:
- Schedule의 시간대: **Asia/Seoul**
- Request method: **POST**
- Headers
  - `Authorization`: `Bearer 발급받은_토큰`
  - `Accept`: `application/vnd.github+json`
  - `Content-Type`: `application/json`
- Notifications: 실패할 때와 작업이 자동으로 꺼질 때 알림 켜기

자동매매 URL: `https://api.github.com/repos/gjhVV/stockList/actions/workflows/kis_paper_trader.yml/dispatches`
데이터 갱신 URL: `https://api.github.com/repos/gjhVV/stockList/actions/workflows/update_low52high52_json.yml/dispatches`

| 작업 | URL | 시각 (한국, 월~금) | crontab | Request body |
|---|---|---|---|---|
| 장중 매도 점검 | 자동매매 | 09:17~14:47, 30분마다 | `17,47 9-14 * * 1-5` | `{"ref":"main","inputs":{"scheduled":"true","mode":"sell_only"}}` |
| 매수·매도 | 자동매매 | 09:25 | `25 9 * * 1-5` | `{"ref":"main","inputs":{"scheduled":"true","mode":"full"}}` |
| 마감 전 매도 점검 | 자동매매 | 15:07 | `7 15 * * 1-5` | `{"ref":"main","inputs":{"scheduled":"true","mode":"sell_only"}}` |
| 데이터 갱신 | 데이터 갱신 | 20:40 | `40 20 * * 1-5` | `{"ref":"main"}` |

`"scheduled":"true"`는 꼭 넣습니다. 빼면 수동 실행으로 처리되어 모의 시뮬레이션만 하고 주문하지 않습니다.
주문 여부는 저장소 변수 `KIS_DRY_RUN`이, 계좌 종류는 `KIS_ENV`가 정합니다.

데이터 갱신은 20:40보다 앞당기지 않습니다. 2026-12-30에 네이버의 당일 외국인·기관 수급이 20:16에는 없었고 20:45에는 있었습니다. 수급이 없으면 전날 수급이 섞이고 작업이 실패로 끝납니다. 이런 날이 잦으면 21:00으로 늦춥니다.
GitHub 예약 실행은 받은 자료가 20:30 이후 것이고 수급 날짜가 당일이면 건너뜁니다(`scripts/daily_update_done.py`). 아니면 밤이나 새벽에 한 번 더 갱신하고 텔레그램도 다시 보냅니다.

## 3. 연결 시험
1. 매수·매도 작업의 body에서 `full`을 `sync_only`로 바꾸고 시험 실행합니다. 잔고만 조회하고 주문하지 않습니다.
2. 응답이 200 또는 204이고, GitHub Actions에 "KIS Paper Auto-Trader (VTS)"가 바로 생기면 성공입니다.
3. body를 `full`로 되돌리고 작업을 켭니다.

| 응답 | 원인 |
|---|---|
| 401 | 토큰이 틀렸거나 만료됨 |
| 403 | 토큰에 Actions 쓰기 권한이 없음 |
| 404 | URL 오타, 또는 토큰에 `stockList`가 선택되지 않음 |
| 422 | body 형식 오류, 또는 `scheduled` 입력이 아직 `main`에 없음 |

## 한투 서버에 접속되지 않을 때
GitHub 서버 지역에 따라 한투 모의투자 서버에 접속되지 않는 경우가 있습니다. 장중에 접속하지 못하면 주문 없이 끝내고, 같은 실행 안에서 다른 서버로 최대 2번 더 시도합니다. 텔레그램 실패 알림은 마지막 시도까지 실패했을 때만 옵니다.

## 한계
- 30분마다 점검하므로 그 사이의 급락에는 바로 대응하지 못합니다. 실시간 손절이 필요하면 상시 서버가 있어야 합니다.
- cron-job.org나 GitHub Actions에 장애가 나면 실행되지 않습니다.
- 공휴일에도 호출되지만 휴장일 목록에 따라 주문은 보내지 않습니다.
