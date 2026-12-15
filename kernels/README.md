# RNGD 커널 소스 빌드

## 빌드 환경

- Linux x86-64, Python 3.12, [Furiosa SDK 패키지 버전](../locks/sdk-current.json)
- SDK의 Python 환경과 AArch64 크로스 컴파일러 활성화 후 저장소 루트에서 실행
- vISA 커널 209개에 Rust `nightly-2026-05-01`, `cargo-furiosa-opt`와 `furiosa-opt-std` 버전 `0.10.0+g4e007045`, `cbor2` 6.3 사용
- `FURIOSA_OPT_ROOT`는 SDK의 `furiosa-opt-std/Cargo.toml`을 포함한 상위 디렉터리
- `FURIOSA_MAPPING_IMPL_LOCAL_PREBUILT`, `FURIOSA_OPT_LOWER_IMPL_LOCAL_PREBUILT`에 SDK의 대응 정적 라이브러리 지정

```bash
bash kernels/build.sh "$SDK"
```

## 소스와 컴파일 설정

| 경로 | 내용 |
|---|---|
| [ops/](ops/), [runtime/](../serving/runtime/rngd/runtime/) | TCL 함수와 공통 연산 |
| [visa/](visa/), [tcp23/src/](visa/tcp23/src/) | TCL 바인딩과 Rust 디바이스 함수 |
| [kernels.json](kernels.json) | 프로그램별 모듈, 함수, 축 크기, 컴파일 상수 |
| [compiler.json](compiler.json) | 설정 ID별 Furiosa 컴파일러 옵션 |
| [sdk/](sdk/) | SDK 호환 코드, 배치 커널, 양자화, SDK6 입력 형상 |
| [build.sh](build.sh) | 전체 빌드 순서와 출력 경로 |

빌드 결과는 저장소 루트의 `build/`에 생성. 설치 방법은 [루트 README](../README.md) 참조.
