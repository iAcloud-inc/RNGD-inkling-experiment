# Inkling 2 Mini Unbound on Furiosa RNGD

```mermaid
flowchart LR
    api["OpenAI 호환 API<br/>텍스트·이미지·도구 호출"] --> serving
    subgraph pool["추론 워커 × 8"]
        serving["vLLM<br/>Furiosa Opt"] --> runtime["Furiosa Torch<br/>TCL"]
        runtime --> npu["RNGD"]
    end
    runtime <--> cache["Mooncake<br/>공유 KV 캐시"]
```

## 처리량

| Context | B1 | B2 합산 | B2 요청당 | B4 합산 | B4 요청당 |
|--------:|------:|-------:|-------:|-------:|------:|
| 1,024 | 86.99 | 111.04 | 55.52 | 178.28 | 44.57 |
| 4,096 | 87.06 | 108.51 | 54.26 | 169.72 | 42.43 |
| 8,192 | 84.63 | 104.71 | 52.36 | 161.80 | 40.45 |
| 16,384 | 85.16 | 105.36 | 52.68 | 163.68 | 40.92 |
| 32,768 | 85.13 | 100.73 | 50.36 | 152.14 | 38.04 |
| 49,152 | 82.06 | 98.33 | 49.17 | 147.20 | 36.80 |
| 65,536 | 80.75 | 96.59 | 48.29 | 142.36 | 35.59 |
| 81,920 | 83.21 | 102.50 | 51.25 | 154.90 | 38.72 |
| 98,304 | 85.01 | 102.80 | 51.40 | 154.52 | 38.63 |
| 114,688 | 85.20 | 103.02 | 51.51 | 153.19 | 38.30 |
| 131,072 | 83.63 | 101.31 | 50.66 | 153.67 | 38.42 |

  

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

- 운영 모델 [nokeepai/Inkling-2-Mini-Unbound](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound)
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
