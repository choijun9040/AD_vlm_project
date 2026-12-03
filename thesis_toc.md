<!-- 자동 생성: scripts/build_thesis.py (2026-12-03). 직접 고치지 말 것 — 장별 초안을 고치고 다시 생성한다. -->

# 비전-언어 모델과 확산 모델의 저정밀 배포를 위한 오버플로 진단 및 잔차 재조정

*Overflow Diagnosis and Residual Rescaling for Low-Precision Deployment of Vision-Language and Diffusion Models*

석사학위논문 목차 · 합본 생성 2026-12-03 · 학교 양식 적용 전

---

# 차 례

Abstract  
표 차례  
그림 차례


Ⅰ. 서론  
    1. 연구 배경  
    2. 연구 목적 및 기여  
    3. 논문 구성


Ⅱ. 관련 연구  
    1. 저정밀 형식과 형식 승격  
    2. 활성 이상치와 fp16 오버플로  
    3. 기존 fp16 오버플로 처방  
    4. 평가 데이터셋


Ⅲ. 진단 및 교정 방법  
    1. 출력 상실과 표현 범위 여유  
    2. 잔차 재조정  
    3. 배수 c 결정과 교정 확인  
    4. 자동 구성 도구  
    5. 배포 검증 절차


Ⅳ. 실험 구성  
    1. 대상 모델  
    2. 데이터와 진단 집합  
    3. 지표  
    4. 실행 환경


Ⅴ. 결과 및 분석  
    1. SDXL VAE 잔차 재조정과 SDXL-VAE-FP16-Fix 비교  
    2. FLUX.1-schnell 잔차 재조정과 Draw Things 공개 설정 비교  
    3. 공식 모델 진단과 교정  
    4. 배포 런타임과 엣지 보드  
    5. 자동 구성 도구 결과  
    6. 진단 표본 수와 목표 여유 민감도


Ⅵ. 결론  
참고 문헌  
부록  
    A. 측정 환경  
    B. 엣지 보드 측정 절차

---

# Abstract

**Overflow Diagnosis and Residual Rescaling for Low-Precision Deployment of
Vision-Language and Diffusion Models**\*

*○○○ (영문 성명, 예: Kim, Ji-Hye)*

*Department of ○○  
Graduate School, Chungbuk National University  
Cheongju, Korea  
Supervised by Professor ○○○*

Deploying vision-language models (VLMs) and diffusion models on edge accelerators without bf16 support requires fp16, and an
activation above the fp16 limit (65,504) makes the entire output for that input invalid (output loss). The vision encoder of Qwen2.5-VL-3B lost its output on 71.5% of 799 DriveLM images, and that of Gemma 4 on all of them along a deployment path without upcasting; the SDXL VAE decoder lost it on all
149 latents generated from driving-scene prompts, and FLUX.1-schnell on all 149 driving-scene prompts without value clipping.

Existing remedies upcast overflowing operations to fp32, fine-tune the model (SDXL-VAE-FP16-Fix), or rescale fixed blocks (Draw Things);
they require an fp32 path, change the model's output, or require per-model tuning.

This thesis proposes a bf16 diagnostic that locates overflowing operations and their maxima on a diagnostic set of 100 inputs disjoint from the evaluation data, and **residual rescaling**, a training-free edit that shrinks the residual stream by a factor c set from that maximum
while leaving the fp32 function unchanged. The layers to edit are found automatically from the operation graph.

With residual rescaling, no fp16 output loss was observed on the evaluation inputs of any target, and, on the two diffusion models compared with existing remedies, the output was closer to the original fp32 output: a median PSNR of 67.8 dB versus 47.4 dB for SDXL-VAE-FP16-Fix, and a median final-latent relative error of 0.0763 versus 0.3226 for the public Draw Things configuration on FLUX.1-schnell. On the VLMs, the vision-encoder output error with residual rescaling was about one third of that with bf16, and the corrected Qwen vision encoder showed no output loss on any of the 799 images with TensorRT fp16 engines on an A100 and a Jetson Orin Nano.

These results show that, when the overflow lies in the residual stream, a training-free correction can keep the numerical difference from the original output small, with no fp16 output loss observed on the evaluated inputs.

**Keywords**: fp16 overflow, overflow diagnosis, residual rescaling, low-precision deployment, vision-language model, diffusion model

\* A thesis for the degree of Master in ○○ 20○○.

---

# 표 차례

표 1. fp16 오버플로 처방 비교  
표 2. 대상 모델에서 잔차 재조정이 변경하는 층  
표 3. 대상 모델과 형식을 변경한 범위  
표 4. 평가 데이터, 진단 집합, 후보 집합  
표 5. SDXL VAE 디코더 상실과 원본 fp32 출력 대비 차이 (운전 장면 생성 잠재 149개)  
표 6. COCO val2017 재구성 상실, 재구성 지표, 원본 fp32 출력 대비 PSNR (5,000장, FP16-Fix 원문 조건, LPIPS는 원문 재현 설정)  
표 7. FLUX.1-schnell 트랜스포머 구성별 상실과 원본 fp32 출력 대비 차이 (운전 장면 프롬프트 149개, 4스텝)  
표 8. 공식 VLM 진단과 fp16 상실 (진단용 DriveLM 학습 100장, 평가 DriveLM 검증 799장)  
표 9. Qwen2.5-VL-3B 비전 인코더 상실과 원본 fp32 출력 대비 차이 (DriveLM 검증 799장)  
표 10. Gemma 4 비전 인코더 상실과 원본 fp32 출력 대비 차이 (경로 (ii), DriveLM 검증 799장)  
표 11. A100 TensorRT 엔진 상실, 지연, 가중치 (공식 Qwen2.5-VL-3B 비전 인코더, DriveLM 검증 799장, 1596×896)  
표 12. Jetson Orin Nano TensorRT 엔진 상실, 지연, 메모리 정점 (공식 Qwen2.5-VL-3B 비전 인코더, DriveLM 검증 799장, 1596×896, 15W 전원 모드)  
표 13. 자동 구성 도구가 식별한 영역과 교정 결과 (다섯 대상, 진단 집합 100개로 구성, 코사인과 상실은 평가 입력)  
표 14. 진단 표본 수별 c 일치 횟수와 후보 집합 최댓값 (후보 집합 500개에서 N개 재표집, 시드 1,000개, 기준 c는 진단 집합 100개로 결정)  
표 15. 목표 여유별 c, 상실, 원본 fp32 출력 대비 차이 (1·2·4배)  
부록 표 1. 측정 환경

---

# 그림 차례

그림 1. 부동소수 형식 표현 상한과 fp16 출력 상실  
그림 2. 진단과 교정 방법 흐름  
그림 3. 잔차 재조정 구조  
그림 4. Qwen2.5-VL-3B 비전 인코더 블록 출력 최댓값 (교정 전후)  
그림 5. SDXL VAE 디코더 복호 결과 예  
그림 6. FLUX.1-schnell 생성 결과 예  
그림 7. 대상별 최댓값과 c  
그림 8. Qwen2.5-VL-3B 생성 답 예  
그림 9. 원본 fp32 출력 대비 상대 오차 중앙값  
그림 10. 실행 경로별 상실과 A100 지연 (공식 Qwen2.5-VL-3B 비전 인코더)
