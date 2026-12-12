import html, re, sys
sys.path.insert(0,'/home/cj/workspace/vlm_project_2/scripts')
D="/home/cj/workspace/vlm_project_2/presentation/deck/project/slides/"
F={  # 그림: (blob, 폭, 높이)
 1:("56e5a9897b208ae0c24c80ab54a1a736",1535,1090), 2:("b87b40d89427134dcb0e95c9b1d490ac",1535,826),
 3:("b05a73f73ab2718116c3764f4193753c",1535,565), 4:("b12d47138c456f45ef094194bbede9ce",1535,568),
 5:("4130460f8fc1dfe84b0cbd25e49a797c",1535,560), 6:("ef448c1d15ae503a3d403ee22ca298e3",1535,662),
 7:("be728bcc3e91a88d8b2cbe4ade397e84",1535,1549), 9:("e86014786332194302dab125835ed686",1535,1307),
 10:("3d53e94402c42feb8e3bb47efb06a485",1535,932), "1b":("e8a7f3420bdea48b7c750c1fbc21b588",1535,620), 11:("ac3e23322d92b4d4bf10a0eadb5e5f99",1535,510)}
LOGO='<img class="logo-l" src="/_blob/f9fd58d0f0036202f8940f2f4f58e1ab" alt="충북대학교">\n<img class="logo-r" src="/_blob/981020eabb322f76c548e9f5bfbb1bdb" alt="AVLAB 자율주행차연구실">\n<p class="pno"></p>'
def img(n,alt,w=None,h=None):
    b,W,H=F[n]
    if w: h=round(w*H/W)
    else: w=round(h*W/H)
    return f'<div class="fig"><img src="/_blob/{b}" alt="{html.escape(alt)}" style="width:{w}px; height:{h}px;"></div>'
def cap(t): return f'<p class="cap">&lt;{t.split(">")[0]}&gt;{t.split(">",1)[1]}</p>'
def slide(sid,band,msg,body,note):
    pm=re.search(r'<p class="punch"[^>]*>.*?</p>',body,re.S); pun=""
    if pm:
        pun=pm.group(0).replace('<p class="punch"','<p class="punch fix"',1); body=(body[:pm.start()]+body[pm.end():]).strip()
    pcls=" p" if pun else ""
    pblk=(pun+"\n") if pun else ""
    s=f'<section id="{sid}">\n<div class="band"></div>\n<h2 class="ttl">{band}</h2>\n<div class="bd full{pcls}">\n{body}\n</div>\n{pblk}{LOGO}\n<aside>{html.escape(note,quote=False)}</aside>\n</section>\n'
    open(D+sid+".html","w").write(s)
def card(h,*ps,cls="card"): return f'<div class="{cls}"><h3>{h}</h3>'+"".join(f"<p>{p}</p>" for p in ps)+"</div>"
def num(big,unit,lab,cls="card"): return f'<div class="{cls}"><p class="big">{big}<span>{unit}</span></p><p class="lab">{lab}</p></div>'
def bars(rows,mx):
    return "".join(f'<div class="bar"><span>{l}</span><div><div class="t{" k" if k else ""}" style="width:{v/mx*100:.1f}%;"></div></div><span class="v">{t}</span></div>' for l,v,t,k in rows)

# 3 연구 배경
slide("bg","I. 서론 — 연구 배경","차량용 엣지 가속기에서는 16비트, 그중에서도 fp16으로 배포해야 하는 경우가 많다",
 '<div class="flow3 lg xl">'
 +card("자율주행 인지와 VLM","장면을 자연어로 설명해 판단 근거를 사람이 읽을 수 있는 형태로 제시","실용 성능의 VLM은 수십억 개의 매개변수")
 +'<p class="arrow">→</p>'
 +card("엣지 가속기의 제약","차량에 탑재되는 가속기의 메모리·연산 예산은 데이터센터 GPU보다 훨씬 작음","→ 16비트 부동소수로 연산과 메모리를 절감")
 +'<p class="arrow">→</p>'
 +card("fp16만 지원하는 대상","bf16은 범위가 fp32와 같지만 지원하지 않는 가속기가 있음","예: Jetson DLA는 fp16과 INT8만 지원 → 16비트는 fp16뿐")
 +'</div>\n<div class="grid2" style="margin-top:36px;">'
 +num("65,504","","fp16의 표현 상한 (지수 5비트·가수 10비트)",cls="card w")+num("≈3.4×10³⁸","","bf16·fp32의 표현 상한 (지수 8비트, bf16 가수 7비트)",cls="card w")
 +'</div>\n<p class="punch">fp16 상한(65,504)을 넘는 활성 하나가 그 입력의 출력 전체를 무효로 만들 수 있음</p>',
 "(약 50초) 비전-언어 모델은 장면 이해를 자연어로 설명함으로써 자율주행 인지에서 판단 근거를 제시할 수 있지만, 수십억 개의 매개변수를 가지고 있어, 차량에 탑재되는 엣지 가속기의 작은 메모리와 연산 예산으로 인해 16비트 부동소수로 배포하는 경우가 많습니다. bf16은 범위가 fp32와 동일하지만 지원하지 않는 가속기가 있으며, 예를 들어 Jetson Deep Learning Accelerator는 fp16과 INT8만 지원하기 때문에 사용할 수 있는 16비트 형식은 fp16뿐입니다. 문제는 fp16의 표현 상한이 65,504로, bf16보다 훨씬 좁다는 점입니다. — 누적 1분")

# 4 문제: 출력 상실
slide("loss","I. 서론 — fp16 출력 상실","fp16 상한을 넘는 연산 하나가 그 입력의 출력 전체를 무효로 만든다 (출력 상실)",
 img("1b","그림 1(b). Qwen2.5-VL-3B 생성 답: 원본 fp32, 무교정 fp16(느낌표만 반복), fp16 + 잔차 재조정",w=1330)+cap("그림 1(b)> Qwen2.5-VL-3B 생성 답: 무교정 fp16의 출력 상실")
 +'<div class="grid3" style="margin-top:22px;">'
 +num("71.5","%","Qwen2.5-VL-3B 비전 인코더의 무교정 fp16 상실 (571/799장)")
 +num("100","%","Gemma 4 비전 인코더, fp32 승격 없이 계산한 fp16 상실 (799/799장)")
 +num("100","%","SDXL VAE 디코더·FLUX.1-schnell(클리핑 끔)의 fp16 상실 (각 149/149개)")
 +'</div>',
 "(약 50초) fp16 상한 65,504를 한 연산이라도 초과하면 그 값이 무한대가 되고 NaN이 전파되어 그 입력의 출력 전체가 무효가 되며, 본 연구에서는 이를 출력 상실이라고 하겠습니다. 위 그림은 nuScenes 전방 카메라 이미지에 대한 Qwen2.5-VL-3B의 생성 답으로, 교정하지 않은 fp16, 즉 무교정 fp16은 느낌표만 반복합니다. 측정한 공개 모델 모두에서 이 현상이 관측되었습니다. Qwen 비전 인코더는 799장 중 571장, 승격이 없는 Gemma 4 비전 인코더는 799장 모두, SDXL VAE 디코더와, fp16 범위를 넘는 값을 잘라 내는 클리핑을 끈 FLUX.1-schnell은 149개 모두에서 출력을 상실하였습니다. — 누적 1분 50초")

# 5 기존 처방
slide("prior","II. 관련 연구 — 기존 fp16 오버플로 처방","기존 처방은 fp32 경로, 재학습, 모델별 조정 중 하나를 대가로 치른다",
 '<div class="grid3 lg">'
 +card("형식 승격","예: Gemma 4 공식 구현","오버플로가 일어나는 연산만 fp32로 계산","<b>한계</b>: fp32 경로가 남아 fp16만 지원하는 가속기에서는 쓸 수 없음")
 +card("미세조정","예: SDXL-VAE-FP16-Fix","내부 활성이 작아지도록 모델을 다시 학습","<b>한계</b>: 학습 비용, 함수가 바뀌어 출력이 원본과 달라짐")
 +card("고정 배수 축소","예: Draw Things","특정 블록을 1/8·1/4로 축소, 잔차 흐름은 fp32","<b>한계</b>: 블록·배수를 모델마다 정하고, 배수가 충분한지 확인할 절차가 없음")
 +'</div>\n<p class="punch">필요한 것: fp16만으로, 학습 없이, 원본 함수를 그대로 — 모델마다 손으로 정하지 않고</p>',
 "(약 45초) 기존 처방은 세 갈래입니다. 형식 승격은 오버플로가 일어나는 연산만 fp32로 계산하므로, fp32 경로가 남아 fp16만 지원하는 가속기에서는 사용할 수 없습니다. 미세조정은 활성이 작아지도록 모델을 다시 학습하므로 학습 비용이 들고, 함수가 바뀌어 출력이 원본과 달라집니다. 고정 배수 축소는 특정 블록을 정해진 배수로 줄이므로, 어느 블록을 몇 배 줄일지를 모델마다 정해야 하고 그 배수가 충분한지 배포 전에 확인하는 절차가 없습니다. 본 논문은 이 처방들이 제안된 모델에서 같은 입력으로 비교합니다.")

# 6 목적·기여
slide("contrib","I. 서론 — 연구 목적 및 기여","목적: 오버플로를 배포 전에 진단하고, 학습 없이 fp16만으로 원본 fp32 출력에 가깝게 실행",
 '<div class="card w" style="margin-bottom:26px; padding:28px 40px;"><p style="font-size:36px;"><b>연구 목적</b>: 오버플로를 배포 전에 진단하고, 학습 없이 fp16만으로 원본 fp32 출력에 가깝게 실행</p></div>'
 +'<div class="grid3 lg xl fill" style="height:470px;">'
 +card("① 표현 범위 여유 진단","bf16 순전파 한 번으로 오버플로 지점과 최댓값 M(상한을 넘는 정도) 측정","→ 교정 배수 c (0 &lt; c &lt; 1) 결정",'<span class="sub">상실 뒤 원인 층을 찾는 사후 진단과 달리 초과 정도를 측정</span>')
 +card("② 잔차 재조정 (RR)","학습 없이 fp32 함수를 유지하고 잔차 흐름만 c배","→ fp16만으로 실행",'<span class="sub">fp32 경로·재학습·모델별 블록과 배수 조정이 필요 없음</span>')
 +card("③ 자동 구성 도구","연산 그래프에서 편집할 층을 탐색","→ 모델마다 직접 지정하지 않음",'<span class="sub">구조가 다른 다섯 대상에 적용</span>')
 +'</div>\n<p class="punch">검증: SDXL VAE·FLUX.1-schnell에서 기존 처방과 비교, 공식 VLM과 TensorRT fp16 엔진에서 확인</p>',
 "(약 1분) 본 논문의 목적은 fp16 배포에서 출력 상실을 일으키는 오버플로를 배포 전에 진단하고, 학습 없이 fp16만으로 실행하면서 원본 fp32 출력과의 차이를 작게 유지하는 것입니다. 기여는 세 가지입니다. 첫 번째로 표현 범위 여유 진단은 모델을 bf16으로 한 번 순전파하여, 배포 전에 fp16 오버플로 지점과 상한을 초과하는 정도를 식별하고 교정 배수 c를 결정합니다. 두 번째로 잔차 재조정은 학습 없이 fp32 함수를 유지하면서, 블록 사이를 잇는 잔차 연결의 값, 즉 잔차 흐름의 크기만 축소하여 fp16만으로 실행합니다. 세 번째로 자동 구성 도구는 오버플로 진단을 통해 식별한 연산에서 연산 그래프를 따라 편집할 층을 찾으므로, 모델마다 편집할 층을 직접 지정할 필요가 없습니다. — 누적 3분 40초")

def note(sid):
    s=open(D+sid+".html").read(); m=re.search(r"<aside>(.*?)</aside>",s,re.S); return html.unescape(m.group(1)) if m else ""
# 관련 연구 맺음 문장: 목적·기여가 앞에 오므로 비교 방침으로
s=open(D+"prior.html").read()
s=s.replace("필요한 것: fp16만으로, 학습 없이, 원본 함수를 그대로 — 모델마다 손으로 정하지 않고","본 논문: 이 처방들이 제안된 모델에서, 같은 입력으로 잔차 재조정과 비교")
open(D+"prior.html","w").write(s)

# 7 전체 흐름
n_flow=note("flow"); n_diag=note("diag"); n_rr=note("rr"); n_tool=note("tool")
slide("flow","III. 진단 및 교정 방법 — 전체 흐름","진단 → 자동 구성 → 확인의 세 단계로 교정한다",
 img(2,"그림 2. 진단 집합 → bf16 진단 → 오버플로 지점과 최댓값 M → c 결정, 원본 모델 → 자동 구성 도구(그래프 추적, 영역 탐색, 편집 적용) → fp32 등가성 확인 → fp16·배포 런타임 상실 확인",h=660)+cap("그림 2> 진단과 교정 방법 흐름"), n_flow)

# 8 진단과 c
slide("diag","III. 진단 및 교정 방법 — 오버플로 진단과 교정 배수 c","bf16으로 한 번 실행해 fp16에서 넘칠 정도(M)를 재고, 교정 배수 c를 정한다",
 '<div class="two">'
 +'<div class="stack lg">'
 +card("bf16으로 측정","범위가 fp32와 같아 넘치지 않음 → fp16이었다면 상한을 얼마나 넘을지 그대로 측정")
 +'<div class="card w"><p class="eq">c = min(1, 2<sup>⌊log₂(32,752 ÷ M)⌋</sup>)</p><p class="lab" style="text-align:center;">목표 32,752 = fp16 상한의 절반 (진단 집합 밖 입력에 대한 여유)</p></div>'
 +card("2의 거듭제곱","가중치 편집에서 지수만 바뀌어 반올림 오차가 없음",'<span class="sub">예: Qwen M = 81,920 → c = 1/4</span>')
 +'</div>'
 +'<div>'+img(4,"그림 4. Qwen2.5-VL-3B 비전 인코더 블록 출력 최댓값. 교정 전 마지막 블록이 81,920으로 fp16 상한을 넘고, 잔차 재조정(c = 1/4) 후에는 모든 블록이 목표 아래",w=900)+cap("그림 4> Qwen2.5-VL-3B 비전 인코더 블록 출력 최댓값 (교정 전후)")+'</div>'
 +'</div>', n_diag.replace("아래 그림 4","오른쪽 그림 4"))

# 9 잔차 재조정
slide("rr","III. 진단 및 교정 방법 — 잔차 재조정","잔차 흐름만 c배로 줄이고, fp32 함수는 그대로 둔다",
 img(3,"그림 3. 잔차 재조정 구조. entry(입력부)와 writer(기록 층)는 ×c, norm(입력 정규화)은 eps ×c², exit(출력부)는 ×1/c, 블록 내부 f는 편집하지 않음",h=520)+cap("그림 3> 잔차 재조정 구조")
 +'<div class="grid3" style="margin-top:22px;">'
 +card("입력부(entry)·기록 층(writer) × c","흐름을 시작하는 임베딩과, 블록 출력을 잔차 흐름에 더하는 층")
 +card("입력 정규화(norm) eps × c²",'잔차 흐름을 읽어 블록에 넣는 정규화 → norm(c·h; eps·c²) = norm(h)')
 +card("출력부(exit) × 1/c","마지막에 흐름을 읽는 정규화가 아닌 층 → 크기를 복원")
 +'</div>', n_rr)

# 10 자동 구성 도구
slide("tool","III. 진단 및 교정 방법 — 자동 구성 도구","연산 그래프를 따라 편집할 층을 자동으로 찾는다",
 img(5,"그림 5. 자동 구성 도구 영역 탐색 모식도(실제 모델이 아닌 예시). 목표 초과 연산(빨강)에서 c배 텐서 영역(파란 띠)을 넓히고, 경계 층에 편집(×c, eps ×c², ×1/c)을 적용한 뒤 fp32 등가성과 fp16 상실 여부를 확인",h=500)+cap("그림 5> 자동 구성 도구 영역 탐색 모식도")
 +'<div class="grid3" style="margin-top:22px;">'
 +card("① 그래프 기록","작은 입력으로 한 번 실행하며 연산마다 입력의 출처와 모듈 경로를 기록")
 +card("② 영역 탐색","목표 초과 연산에서 c를 곱해도 함수가 바뀌지 않는 텐서의 집합(영역)을 양쪽으로 넓힘")
 +card("③ 적용과 확인","영역 경계의 층에 c로 편집을 적용하고 평가 입력에서 fp16 상실 여부를 확인")
 +'</div>', n_tool)

# 11 실험 구성
slide("setup","IV. 실험 구성 — 대상과 비교 기준","기존 처방이 제안된 모델과 공식 VLM에서, 원본 fp32 출력을 기준으로 비교한다",
 '<div class="grid4 lg xl">'
 +card("Qwen2.5-VL-3B","비전 인코더 (공식)","DriveLM 검증 799장",'<span class="sub">비교: bf16</span>')
 +card("Gemma 4","26B-A4B·31B 비전 인코더 (공식)","비전 토큰 280·1,120, 799장",'<span class="sub">비교: 공식 구현(fp32 승격), bf16</span>')
 +card("SDXL VAE","디코더·인코더","생성 잠재 149개, COCO val2017 5,000장",'<span class="sub">비교: FP16-Fix, bf16</span>')
 +card("FLUX.1-schnell","트랜스포머","운전 장면 프롬프트 149개, 4스텝",'<span class="sub">비교: Draw Things, diffusers 클리핑, bf16</span>')
 +'</div>'
 +'<div class="card w" style="margin-top:30px; padding:34px 40px;"><h3 style="font-size:38px;">비교 기준: 원본 모델의 fp32 출력</h3><p style="font-size:32px;">상대 오차 ‖y − y₃₂‖ / ‖y₃₂‖, PSNR, 코사인 (중앙값과 최악값)</p></div>',
 "(약 40초) 대상은 공식 VLM 두 계열과, 기존 처방이 제안된 확산 모델 두 개입니다. Qwen2.5-VL-3B와 Gemma 4는 비전 인코더를 DriveLM 검증 799장으로 평가하였고, SDXL VAE는 FP16-Fix와, FLUX.1-schnell은 Draw Things와 같은 입력에서 비교하였습니다. 교정 배수 c는 평가와 겹치지 않는 학습 분할 100개로 정하였고, 모든 비교의 기준은 원본 모델의 fp32 출력입니다.")

# 12 결과 요약
rows=[("Qwen2.5-VL-3B","571/799","0/799","bf16의 약 1/3"),
      ("Gemma 4 (네 조건)","799/799","0/799","bf16의 약 1/3"),
      ("SDXL VAE 디코더","149/149","0/149","FP16-Fix의 약 1/10"),
      ("FLUX.1-schnell","149/149","0/149","Draw Things의 약 1/4")]
tbl='<table class="tbl lg sum"><tr><th>대상</th><th>무교정 fp16 상실</th><th>RR 상실</th><th>원본 대비 오차</th></tr>'+"".join(f'<tr><td>{a}</td><td>{b}</td><td class="k">{c}</td><td>{d}</td></tr>' for a,b,c,d in rows)+'</table>'
slide("overview","V. 결과 — 요약","모든 대상에서 fp16 상실이 관측되지 않았고, 원본 fp32 출력에 가장 가까웠다",
 '<div class="two r">'
 +'<div>'+img(10,"그림 10. 대상별 원본 fp32 대비 상대 오차 중앙값 막대그래프(로그 축). SDXL VAE 디코더 bf16 0.01431, FP16-Fix 0.02220, RR 0.00209. FLUX bf16 0.1533, Draw Things 0.3226, RR 0.0763. Qwen bf16 0.1835, RR 0.0558. Gemma 4 bf16 0.1189~0.1308, RR 0.0380~0.0433",w=600)+cap("그림 10> 원본 fp32 출력 대비 상대 오차 중앙값")+'</div>'
 +'<div><p class="tcap">&lt;결과 요약&gt; 표 5·7·9·10에서 발췌</p>'+tbl+'</div>'
 +'</div>',
 "(약 40초) 결과를 먼저 요약하면, 네 대상 모두 무교정 fp16은 출력을 상실하였고, 잔차 재조정을 적용하면 평가 입력 전부에서 상실이 관측되지 않았습니다. 왼쪽 그림은 원본 fp32 출력 대비 상대 오차 중앙값으로, 잔차 재조정을 적용한 fp16의 오차는 SDXL VAE에서는 FP16-Fix의 약 1/10, FLUX에서는 Draw Things의 약 1/4, 공식 VLM에서는 bf16의 약 1/3입니다. 모든 대상에서 잔차 재조정을 적용한 fp16이 원본 fp32 출력에 가장 가깝습니다.")

# 13 SDXL VAE
slide("r-sdxl","V. 결과 — SDXL VAE와 FP16-Fix","SDXL VAE: FP16-Fix보다 원본 fp32 출력에 10배 이상 가깝다",
 '<div class="two l">'
 +'<div>'+img(6,"그림 6. 운전 장면 생성 잠재 8개의 복호 결과 4행: 원본 VAE fp32, 원본 VAE fp16(모두 검정, 상실), SDXL-VAE-FP16-Fix fp16, 잔차 재조정 fp16",w=960)+cap("그림 6> SDXL VAE 디코더 복호 결과 예")+'</div>'
 +'<div class="stack">'
 +'<div class="card"><h3>원본 대비 상대 오차 (중앙)</h3>'+bars([("잔차 재조정",0.00209,"0.00209",1),("원본 VAE bf16",0.01431,"0.01431",0),("FP16-Fix",0.02220,"0.02220",0)],0.0222)+'</div>'
 +num("67.8","dB","PSNR 중앙: 잔차 재조정 (FP16-Fix 47.4 dB)")
 +num("+6.9","dB","COCO 재구성 PSNR: 45.1 대 38.2 dB (FP16-Fix 원문 조건)")
 +'</div></div>',
 "(약 45초) SDXL VAE 디코더는 최댓값 M이 약 135만으로 c는 1/64이며, 원본 fp16은 149개 모두에서 출력을 상실하였습니다. FP16-Fix VAE와 잔차 재조정을 적용한 VAE는 상실이 관측되지 않았지만, 원본 출력 대비 상대 오차는 FP16-Fix VAE가 10배 이상 큽니다. 원본 VAE를 bf16으로 실행해도 FP16-Fix보다 원본에 가까우므로, 이 차이는 미세조정으로 변경된 함수에서 비롯됩니다. FP16-Fix의 원문 조건인 COCO 재구성에서도 잔차 재조정을 적용한 VAE의 PSNR이 6.9 dB 높았습니다.")

# 14 FLUX
slide("r-flux","V. 결과 — FLUX.1-schnell과 Draw Things","FLUX.1-schnell: fp16만으로 Draw Things 공개 설정보다 원본에 약 4배 가깝다",
 '<div class="two r">'
 +'<div>'+img(7,"그림 7. 운전 장면 프롬프트 1~4번 생성 결과 4행: 원본 fp32, fp16 클리핑 끔(모두 검정, 상실), Draw Things 공개 설정(상대 오차 0.2326~0.4102), fp16 + 잔차 재조정(0.0608~0.0965)",h=660)+cap("그림 7> FLUX.1-schnell 생성 결과 예")+'</div>'
 +'<div class="stack">'
 +'<div class="card"><h3>최종 잠재 상대 오차 (중앙)</h3>'+bars([("잔차 재조정",0.0763,"0.0763",1),("bf16",0.1533,"0.1533",0),("diffusers 클리핑",0.1656,"0.1656",0),("Draw Things",0.3226,"0.3226",0)],0.3226)+'</div>'
 +num("149 → 0","","클리핑을 끈 fp16 상실 → 잔차 재조정 fp16 상실 (149개)")
 +num("1/8","","M = 230,400 → 교정 배수 c")
 +'</div></div>',
 "(약 40초) FLUX.1-schnell 트랜스포머는 최댓값 M이 약 23만으로 c는 1/8입니다. 클리핑을 끈 fp16은 149개 모두에서 출력을 상실하고, 잔차 재조정을 적용한 FLUX.1-schnell은 fp16만으로 실행해도 상실이 관측되지 않았습니다. 상실이 관측되지 않은 네 구성 중 잔차 재조정을 적용한 구성이 원본 fp32 출력에 가장 가깝고, Draw Things 공개 설정은 그 약 4배, bf16도 약 2배의 오차입니다.")

# 15 공식 VLM
slide("r-vlm","V. 결과 — 공식 VLM (Qwen2.5-VL-3B, Gemma 4)","공식 VLM: fp16 상실이 관측되지 않았고, 원본 대비 오차는 bf16의 약 1/3이다",
 '<div class="two">'
 +'<div class="stack">'
 +'<p class="lab" style="font-size:30px; color:var(--ink); font-weight:700;">Qwen2.5-VL-3B 비전 인코더 (799장)</p>'
 +num("571 → 0","","무교정 fp16 상실 → 잔차 재조정 fp16 상실 (M = 81,920, c = 1/4)")
 +'<div class="card"><h3>원본 대비 상대 오차 (중앙)</h3>'+bars([("잔차 재조정",0.0558,"0.0558",1),("bf16",0.1835,"0.1835",0)],0.1835)+'</div>'
 +num("73.1","%","생성 답이 fp32 생성과 일치한 문항 (bf16 40.9%, 무교정 fp16 22.7%)")
 +'</div>'
 +'<div class="stack">'
 +'<p class="lab" style="font-size:30px; color:var(--ink); font-weight:700;">Gemma 4 비전 인코더 (네 조건, 799장)</p>'
 +card("공식 구현 (두 연산 fp32 승격)","상실 관측되지 않음 — 하지만 fp32 경로가 필요")
 +num("799 → 0","","승격 없는 fp16 상실 → 잔차 재조정 fp16 상실 (네 조건 모두)")
 +'<div class="card"><h3>원본 대비 상대 오차 (중앙)</h3>'+bars([("잔차 재조정",0.0433,"0.038~0.043",1),("bf16",0.1308,"0.119~0.131",0)],0.1308)+'</div>'
 +'</div></div>',
 "(약 1분) 공식 VLM에서도 같은 결과입니다. Qwen 비전 인코더는 무교정 fp16에서 799장 중 571장이 출력을 상실하였고, 잔차 재조정을 적용한 fp16은 상실이 관측되지 않았으며, 원본 대비 상대 오차 중앙값은 bf16의 약 1/3입니다. 생성 답이 fp32 생성과 일치한 문항 비율도 잔차 재조정을 적용한 fp16이 73.1%로 bf16의 40.9%보다 높았습니다. Gemma 4는 비전 인코더 마지막의 스케일 곱과 표준화, 이 두 연산을 fp32로 승격하는 공식 구현에서는 상실이 관측되지 않지만, 승격 없는 fp16에서는 네 조건 모두 799장 전부에서 출력을 상실합니다. 여기에 잔차 재조정을 적용한 fp16은 상실이 관측되지 않았고, 상대 오차는 bf16의 약 1/3입니다.")

# 16 생성 답 예
n_q=note("qwen-fig")
slide("qwen-fig","V. 결과 — Qwen2.5-VL-3B 생성 답 예","무교정 fp16은 「!」만 반복하고, 잔차 재조정은 첫 예에서 fp32와 같은 답을 낸다",
 '<div class="two l">'
 +'<div>'+img(9,"그림 9. DriveLM 검증 이미지 세 장(서로 다른 장면)과 질문별 생성 답. 무교정 fp16은 느낌표만 반복하고, 잔차 재조정은 첫 예에서 fp32와 동일한 답, 세 번째 예의 bf16 답은 fp32와 달라 노란 바탕",h=735)+cap("그림 9> Qwen2.5-VL-3B 생성 답 예")+'</div>'
 +'<div class="stack">'
 +card("무교정 fp16","세 장면 모두 「!」만 반복 — 비전 인코더 출력 상실")
 +card("잔차 재조정 fp16","첫 예에서 fp32와 동일한 답")
 +card("bf16","세 번째 예에서 fp32와 다른 답 (노란 바탕)",'<span class="sub">가수 7비트의 반올림 오차가 층을 지나며 쌓임</span>')
 +'</div></div>', n_q)

# 17 배포 런타임
slide("r-deploy","V. 결과 — 배포 런타임과 엣지 보드","TensorRT fp16 엔진에서도 상실이 관측되지 않았고, bf16 엔진보다 빠르다",
 '<div class="two l">'
 +'<div>'+img(11,"그림 11. (a) PyTorch, A100 TensorRT, Orin Nano TensorRT의 무교정 상실 71.5·68.8·69.5%와 잔차 재조정 0%. (b) A100 지연 p50: fp32 193.7, bf16 109.8, fp16 무교정 113.1, fp16 + RR 102.9 ms",w=980)+cap("그림 11> 실행 경로별 상실과 A100 지연")+'</div>'
 +'<div class="stack">'
 +num("550 → 0","","A100 TensorRT: 무교정 엔진 상실 → 잔차 재조정 엔진 상실 (799장)")
 +num("102.9","ms","A100 지연 p50 (bf16 109.8 ms, fp32 193.7 ms), 가중치 1,348 → 677 MiB (fp32 엔진 대비)")
 +num("555 → 0","","Jetson Orin Nano: 지연은 무교정과 같은 수준(+0.4%)")
 +'</div></div>',
 "(약 50초) 교정한 Qwen 비전 인코더를 TensorRT fp16 엔진으로 빌드해 실제 배포 런타임에서 확인하였습니다. A100에서 무교정 엔진은 799장 중 550장에서 출력을 상실하였고, 잔차 재조정을 적용한 엔진은 상실이 관측되지 않았으며, 지연은 bf16 엔진보다 짧았습니다. fp32 엔진 대비 가중치는 1,348 MiB에서 677 MiB로 줄었습니다. 같은 ONNX 그래프를 Jetson Orin Nano에서 빌드해 799장을 모두 실행해도, 무교정은 555장에서 출력을 상실하였고 잔차 재조정을 적용한 엔진은 상실이 관측되지 않았습니다.")

# 18 자동 구성 도구 결과
ar=[("SDXL VAE 디코더","10","11","0/149"),("SDXL VAE 인코더","16","24","0/5,000"),("Qwen2.5-VL-3B 비전 인코더","2","135","0/799"),
    ("Gemma 4 26B-A4B (280 토큰)","3","124","0/799"),("FLUX.1-schnell 트랜스포머","42","574","0/149")]
t='<table class="tbl xl tall"><tr><th>대상</th><th>출발점</th><th>영역 연산</th><th>교정 후 fp16 상실</th></tr>'+"".join(f'<tr><td>{a}</td><td>{b}</td><td>{c}</td><td class="k">{d}</td></tr>' for a,b,c,d in ar)+'</table>'
slide("r-auto","V. 결과 — 자동 구성 도구","자동 구성 도구가 구조가 다른 다섯 대상의 편집 층을 모두 찾았다",
 '<p class="tcap">&lt;표 13&gt; 자동 구성 도구 영역 식별과 교정 결과 (다섯 대상)</p>'+t+'\n<p class="punch">편집할 층을 대상마다 직접 지정하지 않고, 오버플로 진단이 찾은 연산에서 그래프를 따라 식별</p>',
 "(약 30초) 자동 구성 도구는 구조가 다른 다섯 대상, 즉 SDXL VAE의 디코더와 인코더, Qwen과 Gemma 4의 비전 인코더, FLUX.1-schnell 트랜스포머에서 모두 영역을 찾았고, 교정한 fp16에서 상실이 관측되지 않았습니다. 대상마다 편집할 층을 직접 지정하지 않았습니다.")

# 19 결론 + 한계
slide("concl","VI. 결론","fp16 출력 상실을 배포 전에 진단하고, 학습 없이 잔차 재조정으로 교정한다",
 '<div class="two lg" style="align-items:stretch;">'
 +'<div class="stack">'
 +card("결론","bf16 오버플로 진단으로 fp16 상한을 넘는 지점과 초과 정도를 배포 전에 식별","잔차 재조정은 fp32 함수를 유지하며, 모든 대상의 평가 입력에서 fp16 상실이 관측되지 않음","기존 처방과 같은 모델에서 원본 fp32 출력에 더 가깝고, TensorRT fp16 엔진에서도 유지")
 +card("실무 권고","대표 입력 100개로 bf16 오버플로 진단 → 잔차 흐름이면 잔차 재조정 → 배포 엔진에서 상실 확인")
 +'</div><div class="stack">'
 +card("한계","정규화 뒤 블록 내부(MLP 중간 활성, 어텐션 점수)의 오버플로는 교정할 수 없음 (본 논문의 대상에는 사례 없음)","배포 입력의 활성이 M의 실제 여유(2.27~3.79배)를 넘으면 오버플로 가능","배포 런타임 검증은 Qwen 비전 인코더 하나, 한 처리 해상도","Draw Things 공개 설정은 공개 코드의 정밀도 처리를 PyTorch로 옮긴 재현",cls="card w")
 +card("향후 과제","블록 내부 오버플로까지 교정 범위 확장","다른 VLM·생성 모델과 엣지 가속기(DLA 등)에서 검증",cls="card w")
 +'</div></div>',
 "(약 1분) 정리하면, bf16 오버플로 진단으로 오버플로 지점과 초과 정도를 배포 전에 식별할 수 있고, 잔차 재조정은 학습 없이 fp32 함수를 유지하며, 이를 적용한 모델은 모든 대상의 평가 입력에서 fp16 상실이 관측되지 않았습니다. 기존 처방과 같은 모델에서 원본 fp32 출력에 더 가까웠고, 배포 런타임에서도 유지되었습니다. 한계로, 정규화 뒤 블록 내부의 오버플로는 이 방법으로 교정할 수 없으며, c는 진단 집합의 최댓값으로 정하므로 배포 입력이 실제 여유를 넘으면 오버플로가 가능합니다. 향후 다른 모델과 엣지 가속기로 검증을 확장하겠습니다.")


# ── 2026-12-12 표 포함·메시지 제목 생략 ─────────────────────────────
MD=open("/home/cj/workspace/vlm_project_2/thesis_full_draft.md").read()
def mdtab(n):
    m=re.search(r"^\*\*<표 %d>\*\* (.+)\n\n((?:\|.*\n)+)"%n,MD,flags=re.M)
    rows=[[c.strip() for c in r.strip().strip("|").split("|")] for r in m.group(2).strip().split("\n") if not re.match(r"\|[-: |]+\|$",r)]
    return m.group(1).strip(), rows
def clean(c): return html.escape(re.sub(r"\[\d+\]","",c.replace("**","")),quote=False)
UNITS=[("PSNR","dB"),("지연","ms"),("가중치","MiB"),("메모리 정점","MiB")]
def unitize(rows):
    import re as _r
    h=rows[0]; rows=[list(r) for r in rows]
    for k,c in enumerate(h):
        for key,u in UNITS:
            if c.replace('**','').startswith(key):
                m=_r.match(r"(.*?)(\s*[↑↓])?$",c); rows[0][k]=m.group(1)+", "+u+(m.group(2) or "")
                for r in rows[1:]:
                    r[k]=r[k].replace(" "+u,"")
    return rows
def tbl(n, keep=None, capt=None, drop_unit=False, cls="tbl", ren=None, rows_override=None):
    title,rows=mdtab(n)
    if rows_override: rows=rows_override
    if n in (5,7,11,12): rows=unitize(rows)
    if ren: rows=[[ren.get(c.replace('**',''),c.replace('**','')) if not c.startswith('**') else '**'+ren.get(c.replace('**',''),c.replace('**',''))+'**' for c in r] for r in rows]
    keep=keep or list(range(len(rows[0])))
    h="<tr>"+"".join(f"<th>{clean(rows[0][k])}</th>" for k in keep)+"</tr>"
    b="".join(('<tr class="k">' if r[0].startswith("**") else "<tr>")+"".join(f"<td>{clean(r[k])}</td>" for k in keep)+"</tr>" for r in rows[1:])
    c=capt if capt is not None else f'&lt;표 {n}&gt; {html.escape(title,quote=False)}'
    return (f'<p class="tcap">{c}</p>' if c else "")+f'<table class="{cls}">{h}{b}</table>'
def punch(t): return f'<p class="punch">{t}</p>'

# 기존 처방: 표 1
slide("prior","II. 관련 연구 — 기존 fp16 오버플로 처방","",
 tbl(1,cls="tbl xl tall",rows_override=[[('일부 층의 가중치·eps 값' if c=='기록 층·eps·출력부' else c) for c in r] for r in __import__('importlib').import_module('tables_to_latex').SLIDE_ROWS[1]])+punch("기존 처방은 fp32 경로, 재학습, 모델별 결정 중 하나가 필요 — 잔차 재조정은 fp16만으로, 학습 없이"), note("prior"))

# 결과 요약: 강조 띠
s0=open(D+"overview.html").read()
slide("overview","V. 결과 — 요약","",
 re.search(r'<div class="bd full">\n(.*)\n</div>\n<img class="logo-l"',s0,re.S).group(1)
 +punch("모든 대상에서 fp16 상실이 관측되지 않았고, 원본 fp32 출력에 가장 가까움"), note("overview"))

# SDXL VAE: 그림 6 + 표 5
slide("r-sdxl","V. 결과 — SDXL VAE와 FP16-Fix","",
 tbl(5,cls="tbl xl",ren={'SDXL-VAE-FP16-Fix[10] fp16':'FP16-Fix fp16'})
 +'<div class="grid2" style="margin-top:28px;">'
 +num("1/64","","SDXL VAE 디코더의 최댓값 M = 1,351,680 → 교정 배수 c")
 +num("+6.9","dB","COCO val2017 재구성(FP16-Fix 원문 조건, 5,000장)의 원본 출력 대비 PSNR: 45.1 대 38.2 dB (부록 표 6)")
 +'</div>'+punch("FP16-Fix보다 원본 fp32 출력에 10배 이상 가까움 (상대 오차 0.00209 대 0.02220)"),
 "(약 35초) SDXL VAE 디코더의 최댓값 M은 약 135만으로 c는 1/64입니다. 원본 fp16은 149개 모두에서 출력을 상실하였고, FP16-Fix VAE와 잔차 재조정을 적용한 VAE는 상실이 관측되지 않았습니다. 다만 원본 출력 대비 상대 오차는 FP16-Fix VAE가 잔차 재조정을 적용한 VAE의 10배 이상이며, 원본 VAE를 bf16으로 실행해도 FP16-Fix보다 원본에 가까우므로 이 차이는 미세조정으로 변경된 함수에서 비롯됩니다. FP16-Fix의 원문 조건인 COCO 재구성에서도 잔차 재조정을 적용한 VAE의 PSNR이 6.9 dB 높았습니다.")

slide("q-sdxl","V. 결과 — SDXL VAE 디코더 복호 결과 예","",
 img(6,"그림 6. 운전 장면 생성 잠재 8개의 복호 결과 4행: 원본 VAE fp32, 원본 VAE fp16(모두 검정, 상실), SDXL-VAE-FP16-Fix fp16, 잔차 재조정 fp16",w=1700)+cap("그림 6> SDXL VAE 디코더 복호 결과 예"),
 "(약 20초) 그림 6은 운전 장면 생성 잠재 8개의 복호 결과로, 위에서부터 원본 VAE의 fp32와 fp16, FP16-Fix VAE의 fp16, 잔차 재조정을 적용한 VAE의 fp16입니다. 원본 fp16만 모두 검정으로 출력을 상실하였습니다.")

# FLUX: 그림 7 + 표 7
slide("r-flux","V. 결과 — FLUX.1-schnell과 Draw Things","",
 tbl(7,cls="tbl lg",ren={'fp16, diffusers[33] 기본(±65,504 클리핑)':'fp16, diffusers 클리핑','Draw Things[9] 공개 설정 (잔차 fp32)':'Draw Things 공개 설정','최종 잠재 상대 오차 중앙 (최대) ↓':'잠재 상대 오차 중앙 (최대) ↓'})
 +'<div class="grid2" style="margin-top:24px;">'
 +num("1/8","","FLUX.1-schnell 트랜스포머의 최댓값 M = 230,400 → 교정 배수 c")
 +num("149 → 0","","클리핑을 끈 fp16 상실 → 잔차 재조정 fp16 상실 (프롬프트 149개)")
 +'</div>'+punch("fp16만으로 Draw Things 공개 설정보다 원본에 약 4배 가까움 (0.0763 대 0.3226)"),
 "(약 30초) FLUX.1-schnell 트랜스포머는 최댓값 M이 약 23만이므로 c는 1/8로 결정되었습니다. 클리핑을 끈 fp16은 149개 모두에서 출력을 상실하고, 잔차 재조정을 적용한 FLUX.1-schnell은 fp16만으로 실행해도 상실이 관측되지 않았습니다. 상실이 관측되지 않은 네 구성 중 잔차 재조정을 적용한 구성이 원본 fp32 출력에 가장 가깝고, Draw Things 공개 설정은 그 약 4배, bf16도 약 2배의 오차입니다.")

slide("q-flux","V. 결과 — FLUX.1-schnell 생성 결과 예","",
 '<div class="two" style="grid-template-columns:minmax(0,1fr) minmax(0,0.95fr); gap:40px;">'
 +'<div>'+img(7,"그림 7. 운전 장면 프롬프트 1~4번 생성 결과 4행: 원본 fp32, fp16 클리핑 끔(모두 검정, 상실), Draw Things 공개 설정(상대 오차 0.2326~0.4102), fp16 + 잔차 재조정(0.0608~0.0965)",h=740)+cap("그림 7> FLUX.1-schnell 생성 결과 예")+'</div>'
 +'<div class="stack lg">'
 +card("생성 조건","평가 프롬프트 1~4번, 4스텝, 네 구성 같은 시드")
 +card("2행: 클리핑을 끈 fp16","네 프롬프트 모두 상실 (검정)")
 +card("3행: Draw Things 공개 설정","원본 대비 잠재 상대 오차 0.2326~0.4102")
 +card("4행: 잔차 재조정 fp16","원본 대비 잠재 상대 오차 0.0608~0.0965")
 +'</div></div>',
 "(약 25초) 그림 7은 평가 프롬프트 1번부터 4번의 생성 결과로, 위에서부터 원본 fp32, 클리핑을 끈 fp16, Draw Things 공개 설정, 잔차 재조정을 적용한 fp16입니다. 네 구성 모두 같은 시드이며, 잔차 재조정의 오차는 0.1보다 작고 Draw Things는 0.2를 넘습니다.")

# 공식 VLM: 표 9 + 표 10
slide("r-vlm","V. 결과 — 공식 VLM (Qwen2.5-VL-3B, Gemma 4)","",
 tbl(9)+'<p class="lab" style="margin:8px 0 14px;">생성 답이 fp32 생성과 일치한 문항: fp16 + RR 73.1%, bf16 40.9%, 무교정 fp16 22.7%</p>'
 +tbl(10)+punch("두 모델 모두 fp16 상실이 관측되지 않았고, 원본 대비 오차는 bf16의 약 1/3"), note("r-vlm"))

# 배포: 표 11 + 표 12
slide("r-deploy","V. 결과 — 배포 런타임과 엣지 보드","",
 tbl(11,cls="tbl lg")+'<div style="height:26px;"></div>'+tbl(12,cls="tbl lg")
 +punch("TensorRT fp16 엔진에서도 상실이 관측되지 않았고, bf16 엔진보다 빠르며 가중치는 fp32의 약 절반"), note("r-deploy"))

# 생성 답 예: 정성 결과 쪽은 강조 띠 없이 그림 최대(2026-12-12)


# 부록: 그림 11
slide("deploy-fig","부록 — 그림 11 실행 경로별 상실과 A100 지연","",
 img(11,"그림 11. (a) PyTorch, A100 TensorRT, Orin Nano TensorRT의 무교정 상실 71.5·68.8·69.5%와 잔차 재조정 0%. (b) A100 지연 p50: fp32 193.7, bf16 109.8, fp16 무교정 113.1, fp16 + RR 102.9 ms",w=1500)+cap("그림 11> 실행 경로별 상실과 A100 지연"), "세 실행 경로 모두 무교정 fp16은 68.8~71.5%의 이미지에서 출력을 상실하고, 잔차 재조정을 적용한 fp16은 세 경로 모두 상실이 관측되지 않았습니다. A100 지연 p50은 잔차 재조정 102.9 ms, bf16 109.8 ms, 무교정 fp16 113.1 ms입니다.")
