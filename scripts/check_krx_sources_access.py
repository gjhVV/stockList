"""Can this machine reach the official KRX/data.go.kr data sources? Sends no keys and stores nothing."""

import sys
import urllib.error
import urllib.request

SOURCES = {
    "공공데이터포털 API": "https://apis.data.go.kr/",
    "공공데이터포털 안내": "https://www.data.go.kr/data/15094808/openapi.do",
    "KRX OPEN API 안내": "https://openapi.krx.co.kr/",
}


def main() -> int:
    failed = False
    for name, url in SOURCES.items():
        try:
            with urllib.request.urlopen(url, timeout=20) as r:
                result = f"접속됨 (HTTP {r.status})"
        except urllib.error.HTTPError as e:
            result = f"서버 응답 있음 (HTTP {e.code})"  # 키가 없으니 4xx는 접속 자체는 된다는 뜻
        except OSError as e:
            failed = True
            result = f"접속 실패: {e}"
        print(f"{name}: {result}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
