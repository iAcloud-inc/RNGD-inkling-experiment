# vLLM 소스 패치

운영 http-env의 vllm 0.31.0+cpu에 적용된 파일 2개. 원본 sha256과 수정 sha256은 `PATCHES.json`에 있다.

| 파일 | 변경 |
|---|---|
| `vllm/parser/engine/parser_engine.py` | Inkling tool 인자 스트리밍을 증분 처리로 변경. 원래 코드는 인자 한 글자마다 전체 인자를 다시 합치고 스캔해 O(n²)이었고, 30K자 인자 응답에서 API 서버 이벤트 루프가 44~51초 멈췄다 |
| `vllm/parser/inkling.py` | `_inkling_arg_converter.incremental_member = "args"` 표시 1줄 |

검증: 원본과 수정본의 스트리밍 델타 2,548개 스트림 일치, 64K자 인자 처리 271초 -> 1.4초, 34,558자 인자 응답 중 서버 응답 최대 0.065초.

적용: vllm 휠 설치 후
`python -I vllm-patches/vpatch.py apply "$(python -c 'import sysconfig;print(sysconfig.get_paths()["purelib"])')" vllm-patches`
(설치본이 원본 sha256일 때만 교체하고 결과 sha256을 확인한다.)
