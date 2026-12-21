# Inkling 2 Mini Unbound 3.1 on Furiosa RNGD

```mermaid
flowchart LR
    api["OpenAI 호환 API<br/>텍스트·이미지·도구 호출"] --> serving
    subgraph pool["추론 워커 × 8"]
        serving["vLLM<br/>Furiosa Opt"] --> runtime["Furiosa Torch<br/>TCL"]
        runtime --> npu["RNGD"]
    end
    runtime <--> cache["Mooncake<br/>공유 KV 캐시"]
```

## RNGD 한 장의 vLLM 디코드 처리량

- `unbound-3.1-261217` 설정, RNGD 1장, vLLM 워커 1개
- 첫 토큰부터 마지막 토큰까지 초당 생성 토큰 수(TPS)
- 합산 TPS는 첫 요청의 첫 토큰부터 마지막 요청의 마지막 토큰까지 측정

| 입력 토큰 | B1 | B2 합산 | B2 요청당 | B4 합산 | B4 요청당 |
|--------:|------:|-------:|-------:|-------:|------:|
| 16,384 | 98.17 | 113.98 | 57.02 | 157.69 | 39.46 |
| 130,816 | 97.85 | 미측정 | 미측정 | 153.18 | 38.42 |

| 배치 | 출력 토큰 | 집계 | 측정 빌드 |
|---|---:|---|---|
| B1 | 256 | 3회 실행 × 3시행, 실행별 중앙값의 중앙값 | `unbound-3.1-261217`과 같은 폭 1 경로 |
| B2 | 192 | 3회 실행 × 3시행, 첫 시행 제외 중앙값 | `unbound-3.1-261217`과 같은 폭 2 경로 |
| B4 | 192 | 3회 측정 중앙값 | `swift-261216-a1`, 이후 변경 없는 폭 4 경로 |

- 16K 입력, 같은 카드에서 배포 플래그를 끈 설정과 교차 측정하면 B1 +14.8%, B2 요청당 +12.4%
- 배포 직후 운영 워커에서 잰 1K 입력, 256토큰 출력 기준 B1 102.4, B2 요청당 61.2, B4 요청당 43.5 TPS
- 2026-12-20 B2/B4 MoE와 MLP 후처리 융합(`fixbfpfold_2_std`, `fixbpfoldr_4_std`) 배포 뒤 운영 워커에서 잰 1K 입력, 192토큰 출력 기준 B1 102.5, B2 요청당 62.8, B4 요청당 46.6 TPS, 출력 토큰은 융합 전과 같음
- 같은 카드에서 융합을 끈 설정과 교차 측정하면 B2 요청당 +4.6%(59.98에서 62.76), B4 요청당 +1.1%(45.87에서 46.39)
- 2026-12-21 운영 모델을 Swift에서 Unbound 3.1로 교체한 뒤 운영 워커에서 잰 같은 조건 기준 B1 102.5, B2 요청당 62.8, B4 요청당 46.6 TPS

## CPU 기준 다음 토큰 일치율

- CPU와 RNGD에 같은 토큰 이력을 입력하고 최상위 예측 토큰을 비교
- 프리필에서 생성한 첫 토큰 제외
- Unbound 3.1 가중치 기준 CPU 출력 168건, 폭 1 expert 게인은 Unbound 3.1로 다시 적합한 값

| 배치 | 입력 수 | 일치 토큰 | 비교 토큰 | 일치율 |
|---|---:|---:|---:|---:|
| B1 | 168 | 12,167 | 12,493 | 97.39% |
| B2 | 168 | 12,162 | 12,493 | 97.35% |
| B4 | 168 | 12,179 | 12,493 | 97.49% |

- Swift 가중치 기준으로 B2/B4 융합 적용 전후 116개 입력(9,198스텝)을 다시 채점한 결과 RNGD top-1 토큰이 모두 같음(B2 97.53%, B4 97.38%)

## 환경 정보

- CPU Intel Xeon 6738P 2개, 총 64코어·128스레드
- 호스트 메모리 1TiB, RNGD 8장
- RNGD 드라이버 `2026.4.1` (`11c9a6c`), 펌웨어 `2026.4.2` (`ccc55f2`)
- Ubuntu 24.04.5 LTS, Linux `6.8.0-155-generic`, Python 3.12.3
- [vLLM 0.31.0+cpu](locks/http-env.json), [Inkling용 Furiosa Opt 플러그인](serving/plugin/furiosa_opt_vllm/)
- [Furiosa Torch·TCL 2026.6.0b0, TCC 2026.6.0b1](locks/sdk-current.json)

## 소스와 설치 파일

```text
RNGD-inkling-experiment/
├── kernels/
│   ├── ops/, visa/             TCL 커널과 Rust vISA 연산
│   ├── kernels.json            프로그램별 함수, 축 크기, 컴파일 상수
│   ├── compiler.json           Furiosa 컴파일러 옵션
│   ├── build.py                serving/bin 빌드
│   └── sdk/                    배치 커널, 양자화, SDK6 빌드
├── serving/
│   ├── plugin/                 vLLM 플러그인과 비전 입력 처리
│   ├── runtime/rngd/runtime/   모델 실행, KV 캐시, Mooncake 연동
│   └── schedfair57.py          프리필·디코드 스케줄러
├── locks/                      패키지 버전과 파일별 SHA-256
├── engine.json                 커널과 배치 설정
├── stack.json                  카드, 포트, 스토어 설정
├── install.py                  설치와 무결성 검사
└── stack.py                    서비스 시작·점검·종료
```

## Hugging Face 체크포인트 준비

- 운영 모델 [nokeepai/Inkling-2-Mini-Unbound](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound) v3.1
- Hugging Face CLI로 가중치와 설정 파일 다운로드
- 설치 시 Furiosa SDK로 `inkling-input-tables.safetensors`를 CPU에서 생성

```bash
hf download nokeepai/Inkling-2-Mini-Unbound \
  model-00001-of-00001.safetensors model.safetensors.index.json \
  config.json generation_config.json hf_quant_config.json processor_config.json \
  tokenizer.json tokenizer_config.json special_tokens_map.json chat_template.jinja \
  --revision 6966abffd2f447d3cf32d746a465a0fbdcb0de1e \
  --local-dir "$HOME/inkling-assets/checkpoint"
```

## RNGD 커널 빌드와 vLLM·Mooncake 기동

- [Furiosa SDK와 Rust 빌드 환경](kernels/README.md), [vLLM 가상 환경](locks/http-env.json), C 컴파일러 필요
- SDK와 vLLM은 별도 Python 3.12 가상 환경 사용
- 설치 후에도 SDK, vLLM, Mooncake, 체크포인트 경로 유지
- 기동 시 가용 메모리 256GiB 이상, `furiosa-smi`, `numactl`, `flock`, `ss`, `sha256sum` 필요

```bash
# 설치 경로 예시
SDK="$HOME/venvs/furiosa"
HTTP="$HOME/venvs/vllm"
export FURIOSA_OPT_ROOT="$HOME/src/furiosa-opt"
MOON="$HOME/inkling-assets/mooncake"

"$HTTP/bin/python" -m pip install --target "$MOON" mooncake-transfer-engine-non-cuda==0.3.14
bash kernels/build.sh "$SDK"
python3.12 install.py --sdk "$SDK" --http-env "$HTTP" --mooncake "$MOON" \
  --checkpoint "$HOME/inkling-assets/checkpoint" \
  --destination "$HOME/inkling-service"

cd "$HOME/inkling-service"
python3.12 stack.py up
python3.12 check_pool.py
python3.12 stack.py smoke
```

## OpenAI 호환 API 호출

- 텍스트와 이미지, 스트리밍, 도구 호출 지원
- 대화 이력 포함 요청당 PNG·JPEG 정지 이미지 최대 4장
- 이미지마다 Base64 데이터 URL 사용

- 서버의 설치 디렉터리에서 `curl`과 `jq`로 실행
- 첫 기동 시 발급한 `local` 키로 인증

```bash
jq -er '"Authorization: Bearer " + .local' secrets/clients.json |
  curl -fsS -H @- http://127.0.0.1:18080/v1/chat/completions \
    -H 'Content-Type: application/json' -d '{
      "model": "inkling-rngd",
      "messages": [{"role": "user", "content": "서울의 대표적인 산 두 곳을 알려줘."}],
      "reasoning_effort": "low",
      "max_tokens": 256
    }' | jq -r '.choices[0].message.content'
```
