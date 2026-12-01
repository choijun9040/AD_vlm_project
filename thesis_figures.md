# 학위 논문 그림 목록·캡션 (2026-11-06 전면 수정)

> **규칙.** 캡션마다 **표본 · 형식 · 해상도**를 적는다. 그림 속 글자는 영문, 캡션은 국문. 모든 그림은 `scripts/`의 스크립트로
> 결과 파일에서 다시 만들 수 있다. 이전 그림(학생 모델, fig0~fig7)은 원고에서 빠졌고 파일은 `figures/`에 남아 있다.
> 합본 스크립트가 `**그림 N-M.**` 캡션을 읽고 `FIGURES` 목록(scripts/build_thesis.py)의 기준 문장 뒤에 넣는다.

---

## 그림 목록

| 키 | 원고 번호 | 파일 | 생성 스크립트 | 데이터 |
|---|---|---|---|---|
| 그림 1-1 | <그림 1> | `figures/fig_01.png` | `scripts/plot_thesis_v2.py` | (a) 형식 규격, (b) `env4/dlm_gen_qwen.json`, `data/nuscenes/samples` (그림 5-5의 첫 예) |
| 그림 3-0 | <그림 2> | `figures/fig_02.png` | `scripts/plot_thesis_v2.py` | (개념도) |
| 그림 3-1 | <그림 3> | `figures/fig_03.png` | `scripts/plot_thesis_v2.py` | (개념도) |
| 그림 3-3 | <그림 4> | `figures/fig_04.png` | `scripts/plot_thesis_v2.py` | `env6/qwen_block_profile.json` |
| 그림 3-2 | <그림 5> | `figures/fig_05.png` | `scripts/plot_thesis_v2.py` | (모식도) |
| 그림 5-1 | <그림 6> | `figures/fig_06.png` | `scripts/cmp_sdxl_view.py` (결과 `env8/sdxl_gen_view.png`를 복사) | `env8/sdxl_gen_cmp.latents.pt` (평가 1~8번) |
| 그림 5-6 | <그림 7> | `figures/fig_07.png` | `scripts/plot_thesis_v2.py` | `env8/flux_qual/` |
| 그림 5-2 | <그림 8> | `figures/fig_08.png` | `scripts/plot_thesis_v2.py` | `env4/dlm_gen_qwen.json.calib.json`, `calib100_gemma_*.json`, `dlm_diag_*.json`, `env8/sdxl_calib.json`, `env8/sdxl_gen_cmp.json`, `env8/flux_calib.json`, `env8/flux_rev35.json` |
| 그림 5-5 | <그림 9> | `figures/fig_09.png` | `scripts/plot_thesis_v2.py` | `env4/dlm_gen_qwen.json`, `data/nuscenes/samples`, nuScenes `scene.json`(선정 규칙: 개요 개정 45) |
| 그림 5-3 | <그림 10> | `figures/fig_10.png` | `scripts/plot_thesis_v2.py` | `env4/dlm_fid_qwen.json`, `dlm_fid_gemma_*.json`, `env8/sdxl_gen_bf16.json`, `env8/flux_rev35.json` |
| 그림 5-4 | <그림 11> | `figures/fig_11.png` | `scripts/plot_thesis_v2.py` | `dlm_diag_qwen.json`, `dlm_lat_*.json`, `orin_dlm/results/*.json` |

파일 이름은 원고 합본의 <그림 N>에 맞춘다(png만). 그림 순서가 바뀌어 번호가 달라지면 `scripts/build_thesis.py`가 멈추므로 파일 이름을 함께 바꾼다.
표 이미지는 `figures/tables/table_NN.png`(<표 N>, `scripts/tables_to_latex.py`)이다.

## 캡션

**그림 3-1.** 잔차 재조정 구조. 잔차 흐름의 기록 층(입력부와 블록의 출력 투영)을 c배, 입력 정규화의 eps를 c²배 하면 정규화 출력이 그대로이므로 fp32 함수는 변경되지 않고 잔차 흐름의 크기만 c배가 된다. 정규화가 아닌 층이 흐름을 입력받는 출력부가 있으면 그 층을 1/c배 한다. 그림의 entry는 입력부, writer는 기록 층, norm은 입력 정규화, exit는 출력부이며, ×c 하는 층은 파랑, 편집하지 않는 블록 내부 f(·)는 점선으로 표시하였다. c는 진단용 입력의 최댓값에 곱했을 때 32,752(65,504의 절반) 이하가 되는 가장 큰 2의 거듭제곱(1 이하)이다.

**그림 5-1.** SDXL VAE 디코더 복호 결과 예. 운전 장면 평가 프롬프트 1~8번(시드 0~7)으로 SDXL base 1.0이 생성한 잠재(1024×1024)를 복호해 256×256으로 축소하여 제시하였다. 위에서부터 원본 VAE fp32, 원본 VAE fp16, SDXL-VAE-FP16-Fix fp16, 잔차 재조정 fp16(c = 1/64)이며, 비유한 출력은 검정으로 표시하였다. 프롬프트는 DriveLM 검증 장면의 nuScenes 설명에 고정 접두어를 붙인 것이다(4.2절).

**그림 5-2.** 최댓값과 c. 세로축은 로그 축이고, 점선은 fp16 상한 65,504, 실선은 목표 32,752이다. 진단 집합은 Qwen2.5-VL-3B와 Gemma 4 26B-A4B·31B(비전 토큰 280·1,120)가 DriveLM 학습 100장, SDXL VAE 디코더와 FLUX.1-schnell 변환기가 DriveLM 학습 장면 설명 100개로 만든 운전 장면 프롬프트이다. 막대 위의 값은 c이다.

**그림 5-3.** 원본 fp32 출력 대비 상대 오차 중앙값. 세로축은 로그 축이다. SDXL VAE 디코더는 생성 잠재 149개, FLUX.1-schnell은 운전 장면 프롬프트 149개(4스텝, 최종 잠재), Qwen2.5-VL-3B와 Gemma 4는 비전 인코더 출력(DriveLM 검증 799장)이다. 잔차 재조정과 FP16-Fix는 fp16, Draw Things는 공개 설정(잔차 fp32, 구현 코드의 fp16 누산 포함)의 재현, 회색 막대는 bf16이다. 무교정 fp16은 상실하므로 표시하지 않았다. 범례의 RR은 잔차 재조정이다.

**그림 5-4.** 공식 Qwen2.5-VL-3B 비전 인코더 배포 결과. 입력은 DriveLM 검증 799장(896×1596)이다. (a) PyTorch, A100 TensorRT fp16 엔진, Jetson Orin Nano TensorRT fp16 엔진(15W)에서 무교정과 잔차 재조정의 상실. (b) A100 TensorRT 엔진의 지연 p50(다른 작업이 없는 GPU). 범례의 RR은 잔차 재조정이다.

**그림 1-1.** 16비트 부동소수 형식과 fp16 출력 상실. (a) fp32·bf16·fp16의 부호·지수·가수 비트 수와 표현 상한. (b) nuScenes 전방 카메라 이미지(DriveLM 검증 분할)와 NuScenes-QA 질문에 대한 Qwen2.5-VL-3B의 생성 답으로, 위에서부터 원본 fp32, 비전 인코더를 교정 없이 fp16으로 실행한 결과(출력 상실로 「!」만 반복), 잔차 재조정 fp16(c = 1/4)이다. 그림 5-5의 첫 예와 같은 문항이며, 답은 탐욕 해독으로 생성해 축약하였다. 범례의 RR은 잔차 재조정이다.

**그림 3-0.** 진단과 교정 방법 흐름. 평가와 겹치지 않는 진단 집합을 bf16으로 진단하여 오버플로 지점과 최댓값 M을 찾고, M으로 c를 정한다. 자동 구성 도구(automatic configuration tool)는 원본 모델의 연산 그래프를 추적하고, 오버플로 지점에서 출발해 영역을 탐색하여 편집할 층을 식별한 뒤 c로 편집을 적용한다. 교정한 모델은 평가 입력에서 fp32 등가성과 fp16 실행의 상실을 확인한다.

**그림 3-2.** 자동 구성 도구 영역 탐색 모식도. 실제 모델이 아닌 예시이다. 목표(32,752)를 초과한 연산(빨강)에서 출발해 c배가 되는 텐서의 영역(파란 띠)을 넓히고, 영역에 값을 만드는 선형층은 기록 층(×c, 입력이 이미 영역 안이면 편향만 ×c), 영역의 값을 입력받는 정규화는 eps ×c², 정규화가 아닌 선형층은 출력부(×1/c)로 식별한다. 빨간 점선은 탐색 방향으로, 출발점에서 생산자 쪽(입력 방향)으로는 기록 층(writer)이나 편향만 ×c 하는 층(bias only)에 이를 때까지, 소비자 쪽(출력 방향)으로는 정규화나 출력부(exit)에 이를 때까지 넓힌다. 빨간 사각형은 탐색이 멈추는 경계, 즉 편집하는 층이고, 점선 상자 f(·)는 편집하지 않는다. 파란 실선은 영역 안의 데이터, 회색 실선은 영역을 읽는 연결이다.

**그림 3-3.** Qwen2.5-VL-3B 비전 인코더 블록 출력 최댓값. 진단 집합(DriveLM 학습 100장)을 bf16으로 측정한 블록별 최댓값이며, 세로축은 로그 축이다. 점선은 fp16 상한 65,504, 실선은 목표 32,752이다. 범례의 RR은 잔차 재조정(c = 1/4)이다.

**그림 5-5.** Qwen2.5-VL-3B 생성 답 예. DriveLM 검증 799장에서 무교정 fp16 비전 인코더가 출력을 상실한 서로 다른 세 장면의 예이다. 질문은 NuScenes-QA 검증 문항이고, 답은 탐욕 해독으로 최대 128토큰까지 생성한 것을 줄여 표시하였다. 범례의 RR은 잔차 재조정이다.

**그림 5-6.** FLUX.1-schnell 생성 결과 예. 운전 장면 평가 프롬프트 1~4번(번호 순, 4스텝, 시드 0~3)을 원본 fp32, fp16 클리핑 끔(검정 = 상실), Draw Things 공개 설정, fp16 + 잔차 재조정(c = 1/8)으로 생성하였다. 그림 위의 글은 장면 설명이며, 모든 프롬프트 앞에 고정 접두어 「A dashcam photo of a driving scene:」를 붙였다. 이미지 아래 값은 원본 fp32 대비 최종 잠재 상대 오차이다. 범례의 RR은 잔차 재조정이다.

