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
| 그림 3-4 | <그림 5> | `figures/fig_05.png` | `scripts/plot_thesis_v2.py` (`region()`) | (개념도, 실제 모델이 아닌 예시) |
| 그림 5-1 | <그림 6> | `figures/fig_06.png` | `scripts/cmp_sdxl_view.py` (결과 `env8/sdxl_gen_view.png`를 복사) | `env8/sdxl_gen_cmp.latents.pt` (평가 1~8번) |
| 그림 5-6 | <그림 7> | `figures/fig_07.png` | `scripts/plot_thesis_v2.py` | `env8/flux_qual/` |
| 그림 5-2 | <그림 8> | `figures/fig_08.png` | `scripts/plot_thesis_v2.py` | `env4/dlm_gen_qwen.json.calib.json`, `calib100_gemma_*.json`, `dlm_diag_*.json`, `env8/sdxl_calib.json`, `env8/sdxl_gen_cmp.json`, `env8/flux_calib.json`, `env8/flux_rev35.json` |
| 그림 5-5 | <그림 9> | `figures/fig_09.png` | `scripts/plot_thesis_v2.py` | `env4/dlm_gen_qwen.json`, `data/nuscenes/samples`, nuScenes `scene.json`(선정 규칙: 개요 개정 45) |
| 그림 5-3 | <그림 10> | `figures/fig_10.png` | `scripts/plot_thesis_v2.py` | `env4/dlm_fid_qwen.json`, `dlm_fid_gemma_*.json`, `env8/sdxl_gen_bf16.json`, `env8/flux_rev35.json` |
| 그림 5-4 | <그림 11> | `figures/fig_11.png` | `scripts/plot_thesis_v2.py` | `dlm_diag_qwen.json`, `dlm_lat_*.json`, `orin_dlm/results/*.json` |

파일 이름은 원고 합본의 <그림 N>에 맞춘다(png만). 그림 순서가 바뀌어 번호가 달라지면 `scripts/build_thesis.py`가 멈추므로 파일 이름을 함께 바꾼다.
표 이미지는 `figures/tables/table_NN.png`(<표 N>, `scripts/tables_to_latex.py`)이다.
그림 3-4(영역 탐색 모식도)는 2026-12-01에 원고에서 뺐다가(옛 판의 방향별 문구가 실제 탐색과 다르게 읽힘) 2026-12-03 사용자 「3장 4절 slide_region_search 포함」으로, 그 뒤 다시 그린 발표판(출발점에서 양쪽으로 넓히는 영역, 생산자·소비자 표현 없음)을 원고 규격(13.0cm, 7pt)으로 그려 넣었다. 옛 발표판 파일(`slide_region_search.png`)은 지웠다.

## 캡션

**그림 3-1.** 잔차 재조정 구조. 잔차 흐름의 기록 층(입력부와 블록의 출력 투영)을 c배, 입력 정규화의 eps를 c²배 하면 정규화 출력은 변하지 않으므로 fp32 함수는 변경되지 않고 잔차 흐름의 크기만 c배가 된다. 정규화가 아닌 선형 연산이 흐름을 입력받는 출력부가 있으면 그 가중치를 1/c배 한다. 그림의 entry는 입력부, writer는 기록 층, norm은 입력 정규화, exit는 출력부이며, ×c 하는 층은 파랑, 편집하지 않는 블록 내부 f(·)는 점선으로 표시하였다. c는 진단용 입력의 최댓값에 곱했을 때 32,752(65,504의 절반) 이하가 되는 가장 큰 2의 거듭제곱(1 이하)이다.

**그림 5-1.** SDXL VAE 디코더 복호 결과 예. 운전 장면 평가 프롬프트 1~8번(시드 0~7)으로 SDXL base 1.0이 생성한 잠재(1024×1024)를 복호해 256×256으로 축소하여 제시하였다. 위에서부터 원본 VAE fp32, 원본 VAE fp16, SDXL-VAE-FP16-Fix fp16, 잔차 재조정 fp16(c = 1/64)이며, 비유한 출력은 검정으로 표시하였다. 프롬프트는 DriveLM 검증 장면의 nuScenes 설명에 고정 접두어를 붙인 것이다(4.2절).

**그림 5-2.** 대상별 최댓값과 c. 세로축은 로그 축이고, 점선은 fp16 상한 65,504, 실선은 목표 32,752이다. 진단 집합은 Qwen2.5-VL-3B와 Gemma 4 26B-A4B·31B(비전 토큰 280·1,120)가 DriveLM 학습 100장, SDXL VAE 디코더와 FLUX.1-schnell 트랜스포머가 DriveLM 학습 장면 설명 100개로 생성한 운전 장면 프롬프트이다. 막대 위의 값은 c이다.

**그림 5-3.** 원본 fp32 출력 대비 상대 오차 중앙값. 세로축은 로그 축이다. SDXL VAE 디코더는 생성 잠재 149개, FLUX.1-schnell은 운전 장면 프롬프트 149개(4스텝, 최종 잠재), Qwen2.5-VL-3B와 Gemma 4는 비전 인코더 출력(DriveLM 검증 799장)이다. 잔차 재조정과 FP16-Fix는 fp16, Draw Things는 공개 설정(잔차 fp32, 구현 코드의 fp16 누산 포함)의 재현, 회색 막대는 bf16이다. 막대는 대상마다 bf16, FP16-Fix, Draw Things, 잔차 재조정의 자리에 두고, 해당 비교가 없는 자리는 비웠다. 무교정 fp16은 상실하므로 표시하지 않았다. 범례의 RR은 잔차 재조정이다.

**그림 5-4.** 실행 경로별 상실과 A100 지연 (Qwen2.5-VL-3B 비전 인코더). 입력은 DriveLM 검증 799장(1596×896)이다. (a) PyTorch, A100 TensorRT fp16 엔진, Jetson Orin Nano TensorRT fp16 엔진(15W 전원 모드)에서 무교정과 잔차 재조정의 상실. (b) A100 TensorRT 엔진의 지연 p50(다른 작업이 없는 GPU). 범례의 RR은 잔차 재조정이다.

**그림 1-1.** 부동소수 형식 표현 상한과 fp16 출력 상실. (a) fp32·bf16·fp16의 부호·지수·가수 비트 수와 표현 상한. (b) nuScenes 전방 카메라 이미지(DriveLM 검증 분할)와 NuScenes-QA 질문에 대한 Qwen2.5-VL-3B의 생성 답으로, 위에서부터 원본 fp32, 비전 인코더를 교정 없이 fp16으로 실행한 결과(출력 상실로 「!」만 반복), 잔차 재조정 fp16(c = 1/4)이다. [그림:5-5]의 첫 예와 같은 문항이며, 답은 탐욕 해독으로 생성해 축약하였다. 범례의 RR은 잔차 재조정이다.

**그림 3-0.** 진단과 교정 방법 흐름. 평가와 겹치지 않는 진단 집합을 bf16으로 진단하여 오버플로 지점과 최댓값 M을 식별하고, M으로 c를 정한다. 자동 구성 도구(automatic configuration tool)는 원본 모델의 연산 그래프를 추적하고, 목표 초과 연산(오버플로 지점 포함)에서 출발해 영역을 탐색하여 편집할 층을 식별한 뒤 c로 편집을 적용한다. 교정한 모델은 평가 입력에서 fp32 등가성과 fp16 실행의 상실을 확인한다.

**그림 3-3.** Qwen2.5-VL-3B 비전 인코더 블록 출력 최댓값 (교정 전후). 진단 집합(DriveLM 학습 100장)을 bf16으로 측정한 블록별 최댓값이며, 세로축은 로그 축이다. 점선은 fp16 상한 65,504, 실선은 목표 32,752이다. 범례의 RR은 잔차 재조정(c = 1/4)이다.

**그림 3-4.** 자동 구성 도구 영역 탐색 모식도. 실제 모델이 아닌 예시 그래프이다. 회색 상자는 기록한 연산, 빨간 상자는 목표(32,752) 초과 연산(출발점), 빨간 점선 화살표는 출발점에서 입력 쪽과 출력 쪽으로 넓히는 탐색, 파란 점선 띠는 영역(c배 텐서)이다. 파란 굵은 글자는 영역 경계의 층에 적용하는 편집(입력부와 기록 층 ×c, 입력 정규화 eps ×c², 출력부 ×1/c)이고, 점선 상자 f(·)는 편집하지 않는 블록 내부이다. 편집 뒤 평가 입력에서 fp32 등가성과 fp16 상실 여부를 확인한다.

**그림 5-5.** Qwen2.5-VL-3B 생성 답 예. DriveLM 검증 799장에서 무교정 fp16 비전 인코더가 출력을 상실한 서로 다른 세 장면의 예이다. 질문은 NuScenes-QA 검증 문항이고, 답은 탐욕 해독으로 최대 128토큰까지 생성한 것을 줄여 표시하였고, 표시한 부분이 fp32 생성과 다른 답은 노란 바탕으로 표시하였다. 범례의 RR은 잔차 재조정이다.

**그림 5-6.** FLUX.1-schnell 생성 결과 예. 운전 장면 평가 프롬프트 1~4번(번호 순, 4스텝, 시드 0~3)을 원본 fp32, fp16 클리핑 끔(검정 = 상실), Draw Things 공개 설정, fp16 + 잔차 재조정(c = 1/8)으로 생성하였다. 그림 위의 글은 장면 설명이며, 모든 프롬프트 앞에 고정 접두어 「A dashcam photo of a driving scene:」를 붙였다. 이미지 아래 값은 원본 fp32 대비 최종 잠재 상대 오차이다. 범례의 RR은 잔차 재조정이다.

