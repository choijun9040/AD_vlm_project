"""TensorRT가 fp16 빌드에서 **오버플로 레이어를 자동으로 fp32로 남기는가** (7장 7.2, 약점 F).

**왜 필수인가.** 본 논문은 "fp16 배포에서 비전 타워 마지막 블록이 표현 범위를 넘어
출력을 상실한다"고 주장한다. 그런데 `trtexec --fp16`은 fp16을 *허용*하는 것이지 강제가 아니며,
TensorRT는 정확도를 위해 레이어별로 fp32를 남길 수 있다. **자동으로 회피된다면
"아무도 재지 않아 위험하다"는 문제 제기 자체가 약해진다.** 심사에서 나올 질문이고
지금 답이 없다.

이것은 **Orin에 대한 질문이 아니라 TensorRT의 정밀도 배치 정책에 대한 질문**이므로
A100에서 답할 수 있다. 보드 작업보다 먼저 해야 한다 — 결과에 따라 7장에서 무엇을
재야 하는지가 바뀐다.

세 조건을 빌드해 (a) 마지막 블록 레이어들이 실제로 어떤 정밀도로 배치됐는지,
(b) 같은 250장에서 출력에 NaN/Inf가 나오는 비율을 본다.

  관행   : fp16 허용 (실제 배포 관행)
  엄격   : fp16 강제 (OBEY precision constraints + TF32 끔)
  대조군 : fp32

실행:
    /venv/trt/bin/python scripts/trt_precision_probe.py \
        --onnx onnx/tower_baseline_v2_native.onnx --npz trt_inputs.npz
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np

# **tensorrt import를 늦춘다 (2026-09-18).** 이 스크립트는 Orin 보드에서 돌지만
# 인자 파싱과 `--help`는 개발기에서도 확인할 수 있어야 한다. 모듈 최상단에서
# import하면 tensorrt 없는 곳에서 `--help`조차 `ModuleNotFoundError`로 죽어,
# 보드에 올리기 전에 플래그 오타를 못 잡는다(O10에서 훑다 발견).
trt = None


def _load_trt():
    """실제로 엔진을 만들 때만 tensorrt를 올린다."""
    global trt
    if trt is None:
        import tensorrt as _trt
        trt = _trt


def build(onnx_path, mode, workspace_gb=24, log_path=None, plan_cache=None, timing_cache=None):
    """엔진을 빌드하고 (engine, 빌드 로그) 를 돌려준다.

    plan_cache(경로)를 주면 빌드한 엔진과 로그를 남기고, 이미 있으면 빌드하지 않고 불러온다 — 이어 하기용 (2026-11-03)."""
    if plan_cache and Path(plan_cache).exists() and Path(plan_cache + ".log.txt").exists():
        class Q(trt.ILogger):
            def __init__(self):
                trt.ILogger.__init__(self)

            def log(self, severity, msg):
                pass
        print(f"  [{mode}] 저장한 엔진을 불러온다 — {plan_cache}", flush=True)
        eng = trt.Runtime(Q()).deserialize_cuda_engine(Path(plan_cache).read_bytes())
        return eng, Path(plan_cache + ".log.txt").read_text().split("\n")
    lines = []

    class Cap(trt.ILogger):
        def __init__(self):
            trt.ILogger.__init__(self)
        def log(self, severity, msg):
            lines.append(f"[{severity.name}] {msg}")

    logger = Cap()
    logger.min_severity = trt.ILogger.Severity.VERBOSE
    builder = trt.Builder(logger)
    # **typed (2026-10-02, 6.4h).** 강타입 — 정밀도를 그래프의 자료형이 정한다(trtexec --stronglyTyped와 같다).
    # 정밀도 플래그(FP16 등)는 함께 쓸 수 없다. TensorRT 11은 모든 네트워크를 이렇게 빌드한다.
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    if mode == "typed":
        flags |= 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)
    # **parse(bytes)가 아니라 parse_from_file을 써야 한다.** 이 그래프는 가중치를
    # 외부 데이터(.onnx.data)로 두는데, 바이트만 넘기면 파서가 그 상대 경로를
    # 해석하지 못해 "Failed to import initializer"로 죽는다(실측).
    if not parser.parse_from_file(str(onnx_path)):
        for i in range(parser.num_errors):
            print("  파서 오류:", parser.get_error(i))
        raise SystemExit("ONNX 파싱 실패")

    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb << 30)
    # 타이밍 캐시 (2026-11-03) — 커널 후보의 시간 측정값을 파일에 누적한다. 빌드가 끊겨 다시 할 때 이미 잰 층은 재지 않는다
    tc = None
    if timing_cache:
        blob = Path(timing_cache).read_bytes() if Path(timing_cache).exists() else b""
        tc = cfg.create_timing_cache(blob)
        cfg.set_timing_cache(tc, False)
    if mode in ("fp16", "strict"):
        cfg.set_flag(trt.BuilderFlag.FP16)
    if mode == "bf16":
        # **가장 명백한 대안.** bf16은 지수부가 fp32와 같아 한계가 3.4e38이므로
        # 이 오버플로가 원리상 일어나지 않는다. 심사에서 "그냥 bf16 쓰면 되지 않나"가
        # 나올 질문이므로 상실률과 **지연시간**을 함께 재 답을 준비한다.
        if not hasattr(trt.BuilderFlag, "BF16"):
            raise RuntimeError("이 TensorRT 빌드에 BF16 플래그가 없다")
        cfg.set_flag(trt.BuilderFlag.BF16)
    if mode == "strict":
        # fp16을 **강제**한다: 정밀도 제약을 그대로 지키고 TF32도 끈다
        cfg.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
        if hasattr(trt.BuilderFlag, "TF32"):
            cfg.clear_flag(trt.BuilderFlag.TF32)
        for i in range(network.num_layers):
            layer = network.get_layer(i)
            if layer.type not in (trt.LayerType.SHAPE, trt.LayerType.CONSTANT,
                                  trt.LayerType.IDENTITY):
                layer.precision = trt.float16
    print(f"  [{mode}] 빌드 중 (레이어 {network.num_layers}개) …", flush=True)
    plan = builder.build_serialized_network(network, cfg)
    if log_path:
        Path(log_path).write_text("\n".join(lines))   # 실패해도 로그는 남긴다
    if plan is None:
        raise RuntimeError(f"[{mode}] 엔진 빌드 실패 — 로그: {log_path}")
    if tc is not None:
        Path(timing_cache).parent.mkdir(parents=True, exist_ok=True)
        Path(timing_cache + ".tmp").write_bytes(bytes(cfg.get_timing_cache().serialize()))
        Path(timing_cache + ".tmp").replace(timing_cache)
    if plan_cache:
        Path(plan_cache).parent.mkdir(parents=True, exist_ok=True)
        Path(plan_cache + ".log.txt").write_text("\n".join(lines))
        Path(plan_cache + ".tmp").write_bytes(bytes(plan))
        Path(plan_cache + ".tmp").replace(plan_cache)
    rt = trt.Runtime(logger)
    # 로그 메시지 하나에 여러 줄이 들어 있다(층 정보) — 저장했다 불러온 경로와 같게 줄 단위로 나눠 넘긴다 (2026-11-03:
    # 새로 빌드하면 「Half 0 / Float 0」, 불러오면 「Half 8 / Float 8」로 집계가 갈렸다)
    return rt.deserialize_cuda_engine(plan), "\n".join(lines).split("\n")


def layer_precisions(lines):
    """빌드 로그의 "Engine Layer Information"에서 텐서 정밀도를 센다.

    주의: 파싱 단계의 `[FLOAT]` 표기는 **ONNX 그래프의 dtype**이지 엔진이 고른
    정밀도가 아니다. 실제 배치는 로그 끝의 Engine Layer Information에
    `Half[...]` / `Float[...]` 형태로 나온다.

    또 하나: TRT는 대부분을 `Myelin` 노드 하나로 융합하므로 **개별 레이어 정밀도가
    보이지 않을 수 있다.** 그때는 Total Weights Memory로 판단한다 — fp16이면
    fp32의 절반이다(실측: 2.7 GB → 1.45 GB).
    """
    prec, weights_mb = {"Half": 0, "Float": 0, "Int8": 0}, None
    in_eli = False
    for l in lines:
        if "Engine Layer Information" in l:
            in_eli = True
            continue
        if "Total Weights Memory" in l:
            m = re.search(r"(\d+)\s*bytes", l)
            if m:
                weights_mb = int(m.group(1)) / 2**20
        if in_eli and l.startswith("Layer("):
            for t in ("Half", "Float", "Int8"):
                prec[t] += len(re.findall(rf"\b{t}\[", l))
    prec["_weights_mb"] = weights_mb
    return prec


def _cudart():
    # cuda-python 13.x부터 경로가 cuda.bindings.runtime으로 바뀌었다(구버전은 cuda.cudart).
    try:
        from cuda.bindings import runtime as cudart
    except ImportError:
        from cuda import cudart
    return cudart


def _runner(engine, cudart):
    """엔진 하나를 감싼 실행 함수 — 입력 배열을 받아 출력 배열을 돌려준다."""
    ctx = engine.create_execution_context()
    i_name, o_name = engine.get_tensor_name(0), engine.get_tensor_name(1)
    i_dt = trt.nptype(engine.get_tensor_dtype(i_name))
    o_dt = trt.nptype(engine.get_tensor_dtype(o_name))
    o_shape = tuple(engine.get_tensor_shape(o_name))
    nb_i = int(np.prod(tuple(engine.get_tensor_shape(i_name)))) * np.dtype(i_dt).itemsize
    nb_o = int(np.prod(o_shape)) * np.dtype(o_dt).itemsize
    d_in = cudart.cudaMalloc(nb_i)[1]
    d_out = cudart.cudaMalloc(nb_o)[1]
    stream = cudart.cudaStreamCreate()[1]

    def f(x):
        x = np.ascontiguousarray(x, dtype=i_dt)
        out = np.empty(o_shape, dtype=o_dt)
        cudart.cudaMemcpyAsync(d_in, x.ctypes.data, x.nbytes,
                               cudart.cudaMemcpyKind.cudaMemcpyHostToDevice, stream)
        ctx.set_tensor_address(i_name, int(d_in))
        ctx.set_tensor_address(o_name, int(d_out))
        ctx.execute_async_v3(stream)
        cudart.cudaMemcpyAsync(out.ctypes.data, d_out, out.nbytes,
                               cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost, stream)
        cudart.cudaStreamSynchronize(stream)
        return out
    return f


def run(engine, inputs, engine2=None, per_image=None, save=None, ref=None, state=None, checkpoint=None, every=50):
    """engine2가 있으면 **분할 엔진**이다(2026-10-01, 사전 등록 6.4d): 1부 출력을 2부 입력으로
    넘기고 상실은 2부의 최종 출력에서 판정한다. 두 엔진 사이 텐서는 엔진의 입출력 형식(기본 fp32)을
    그대로 따른다.

    per_image: 리스트를 주면 이미지별 (비유한 여부, 유한값 absmax, 지연 ms)를 덧붙인다 — 집계에는 영향 없음.
    지연(2026-12-01 개정): 첫 입력으로 따로 3회 예열한 뒤(기록하지 않음) **모든 입력**의 지연으로 p50·p95를 구한다.
    이전 판은 `sorted(lat)[2:]`로 가장 빠른 두 값을 버렸다(주석은 「처음 두 번은 워밍업」 — 약점 L23).
    이미지별 지연은 결과의 `latency_ms["per_image"]`에 순서대로 남긴다."""
    # cuda-python 13.x부터 경로가 cuda.bindings.runtime으로 바뀌었다(구버전은 cuda.cudart).
    try:
        from cuda.bindings import runtime as cudart
    except ImportError:
        from cuda import cudart
    f1 = _runner(engine, cudart)
    f2 = _runner(engine2, cudart) if engine2 is not None else None
    import time
    bad, maxes, lat, coss, start = 0, [], [], [], 0
    if state:                                   # 이어 하기 — 저장한 누적값에서 다음 장부터
        bad, maxes, lat, coss, start = state["bad"], state["maxes"], state["lat"], state["coss"], state["i"]
        if per_image is not None:
            per_image.extend(state.get("per_image", []))
        print(f"  [이어서] {start}장부터", flush=True)
    for _ in range(3):                          # 예열 3회 — 지연 집계에 넣지 않는다(Orin 측정과 같은 횟수)
        _w = f1(inputs[start])
        if f2 is not None:
            f2(_w)
    for i, x in enumerate(inputs):
        if i < start:
            continue
        if checkpoint is not None and i > start and i % every == 0:
            checkpoint({"i": i, "bad": bad, "maxes": maxes, "lat": lat, "coss": coss,
                        "per_image": list(per_image) if per_image is not None else []})
        t0 = time.perf_counter()
        out = f1(x)
        if f2 is not None:
            out = f2(out)
        lat.append((time.perf_counter() - t0) * 1000)
        # 출력 저장·비교 (2026-11-03, 사전 등록 개정 7 실험 3) — 기준 엔진 출력(fp16로 저장)과 이미지별 코사인
        if save is not None:
            save[i] = out.astype(np.float16)
        cs = None
        if ref is not None:
            a, b = np.asarray(ref[i], dtype=np.float64).ravel(), out.astype(np.float64).ravel()
            if np.isfinite(b).all():
                cs = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
            coss.append(cs)
        nf = not np.isfinite(out).all()
        if nf:
            bad += 1
        fin = out[np.isfinite(out)]
        if fin.size:
            maxes.append(float(np.abs(fin).max()))
        if per_image is not None:
            per_image.append({"nonfinite": bool(nf),
                              "absmax_finite": float(np.abs(fin).max()) if fin.size else None,
                              "latency_ms": lat[-1], "cos_ref": cs})
    # 예열은 위에서 따로 했으므로 모든 입력의 지연을 그대로 쓴다(2026-12-01, L23)
    cstat = None
    if ref is not None:
        fin_c = [c for c in coss if c is not None]
        cstat = {"n_finite": len(fin_c), "n": len(coss),
                 "min": min(fin_c) if fin_c else None,
                 "p01": float(np.percentile(fin_c, 1)) if fin_c else None,
                 "median": float(np.median(fin_c)) if fin_c else None}
    return (bad / len(inputs), (float(np.median(maxes)) if maxes else None),
            {"p50": float(np.median(lat)), "p95": float(np.percentile(lat, 95)), "n": len(lat), "warmup": 3,
             "per_image": [round(v, 4) for v in lat]}
            if lat else None, cstat)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--onnx2", default=None,
                    help="분할 엔진의 2부(블록 K..끝→merger). 주면 --onnx(1부) 출력을 이어 받는다")
    ap.add_argument("--npz", required=True, help="미리 전처리한 pixel_values 묶음")
    ap.add_argument("--modes", default="fp32,fp16,bf16")
    ap.add_argument("--workspace_gb", type=int, default=24)
    ap.add_argument("--out", default="eval_results/trt_precision_probe.json")
    ap.add_argument("--save_out", default=None, help="--save_mode 조건의 출력을 이 .npy(fp16)로 저장 — 다른 실행의 코사인 기준")
    ap.add_argument("--save_mode", default="fp32")
    ap.add_argument("--plan_dir", default=None, help="빌드한 엔진을 여러 측정이 함께 쓰는 폴더(끝나도 지우지 않는다)")
    ap.add_argument("--timing_cache", default=None, help="TensorRT 타이밍 캐시 파일(빌드마다 누적)")
    ap.add_argument("--cos_ref", default=None, help="이 .npy(기준 출력)와 조건마다 이미지별 코사인을 잰다")
    ap.add_argument("--per_image", default=None,
                    help="조건·이미지별 비유한 여부·유한값 absmax·지연과 이미지 이름(npz의 _names)·장면 토큰을 "
                         "jsonl로 저장('w'). 이름이 없는 옛 npz면 image는 키(0000…)로 남긴다")
    args = ap.parse_args()
    _load_trt()          # 파싱이 끝난 뒤에 올린다 — --help는 여기 오지 않는다

    z = np.load(args.npz)
    keys = sorted(k for k in z.files if not k.startswith("_"))   # '_names' 등은 입력이 아니다
    inputs = [z[k] for k in keys]
    names = [str(n) for n in z["_names"]] if "_names" in z.files else list(keys)
    print(f"[입력] {len(inputs)}장, 형상 {inputs[0].shape}")
    print(f"[ONNX] {args.onnx}\n")

    res = {"onnx": args.onnx, "onnx2": args.onnx2, "n_images": len(inputs),
           "trt": trt.__version__, "modes": {}}
    pi_f = None
    if args.per_image:
        scenes = {}
        try:
            import sys
            sys.path.append(str(Path(__file__).parent))
            from scene_map import image_to_scene
            scenes = image_to_scene()
        except Exception as e:
            print(f"  [경고] 장면 매핑 실패({type(e).__name__}: {e}) — scene은 null")
        pi_f = True                     # 이미지별 기록은 끝에 한 번에 쓴다(이어 하기 때 앞 조건 기록이 지워지지 않게)
    # 이어 하기 (2026-11-03) — 끝난 조건의 결과·이미지별 기록과 진행 중 조건의 누적값을 `<out>.partial.json`에, 빌드한 엔진을
    # `<out>.plans/`에 둔다. 같은 명령으로 다시 실행하면 끝난 조건은 건너뛰고, 진행 중 조건은 엔진을 다시 빌드하지 않고 이어 간다
    part_p, plans = Path(args.out + ".partial.json"), (args.plan_dir or args.out + ".plans")

    def _plan(onnx, mode):
        # 엔진 이름은 그래프(경로·크기·수정 시각)와 조건으로 정한다 — --plan_dir를 여러 측정이 함께 쓰면 같은 엔진을 다시 빌드하지 않는다
        import hashlib
        st_ = Path(onnx).stat()
        h = hashlib.sha1(f"{Path(onnx).resolve()}|{st_.st_size}|{st_.st_mtime_ns}".encode()).hexdigest()[:12]
        return f"{plans}/{Path(onnx).stem}_{h}_{mode}.plan"
    sig = json.dumps({"onnx": args.onnx, "onnx2": args.onnx2, "npz": args.npz, "modes": args.modes,
                      "save_out": args.save_out, "cos_ref": args.cos_ref})
    part = json.loads(part_p.read_text()) if part_p.exists() else None
    if part is not None and part.get("sig") != sig:
        print("  [이어 하기] 명령이 달라 이전 진행 기록을 쓰지 않는다"); part = None
    part = part or {"sig": sig, "done": {}, "rows": [], "cur": None}

    def _psave():
        part_p.with_suffix(".tmp").write_text(json.dumps(part, ensure_ascii=False))
        part_p.with_suffix(".tmp").replace(part_p)
    for mode in args.modes.split(","):
        mode = mode.strip()
        logp = f"logs/trt_build_{mode}.log"
        if mode in part["done"]:
            res["modes"][mode] = part["done"][mode]
            print(f"  [{mode}] 끝난 조건 — 건너뛴다")
            continue
        try:
            eng, lines = build(args.onnx, mode, args.workspace_gb, logp, plan_cache=_plan(args.onnx, mode),
                               timing_cache=args.timing_cache)
            eng2 = None
            if args.onnx2:
                eng2, lines2 = build(args.onnx2, mode, args.workspace_gb,
                                     logp.replace(".log", "_p2.log"), plan_cache=_plan(args.onnx2, mode),
                                     timing_cache=args.timing_cache)
                lines = lines + lines2
        except Exception as e:
            # 한 조건이 실패해도 나머지는 계속한다. 특히 strict는 TRT 10.12부터
            # layer.precision이 deprecated(강타입으로 대체)라 실패할 수 있는데,
            # **관행 조건이 이미 상실을 재현하면 strict는 없어도 결론이 선다.**
            print(f"  [{mode}] 실패 — {type(e).__name__}: {str(e)[:120]}")
            res["modes"][mode] = {"failed": f"{type(e).__name__}: {str(e)[:200]}",
                                  "build_log": logp}
            part["done"][mode] = res["modes"][mode]; _psave()
            continue
        prec = layer_precisions(lines)
        pi = [] if pi_f else None
        save = None
        cur = part["cur"] if part["cur"] and part["cur"].get("mode") == mode else None
        if args.save_out and mode == args.save_mode:
            if cur and Path(args.save_out).exists():    # 이어 하기 — 이미 쓴 장은 그대로 둔다
                save = np.load(args.save_out, mmap_mode="r+")
            else:
                o0 = _runner(eng, _cudart())(inputs[0])            # 출력 형상을 알기 위해 한 장 먼저
                if eng2 is not None:
                    o0 = _runner(eng2, _cudart())(o0)
                save = np.lib.format.open_memmap(args.save_out, mode="w+", dtype=np.float16, shape=(len(inputs),) + o0.shape)
        ref = np.load(args.cos_ref, mmap_mode="r") if args.cos_ref else None

        def _ck(st, mode=mode, save=save):
            if save is not None:
                save.flush()
            part["cur"] = {"mode": mode, **st}; _psave()
        nan_rate, absmax, lat, cstat = run(eng, inputs, eng2, pi, save=save, ref=ref,
                                           state=cur, checkpoint=_ck)
        if save is not None:
            save.flush(); del save
            print(f"  [{mode}] 출력 저장: {args.save_out}")
        if cstat:
            print(f"  [{mode}] 기준 대비 코사인 최소 {cstat['min']} · p01 {cstat['p01']} · 중앙 {cstat['median']} "
                  f"(유한 {cstat['n_finite']}/{cstat['n']})")
        if pi_f:
            for nm, row in zip(names, pi):
                part["rows"].append({"mode": mode, "onnx": args.onnx, "onnx2": args.onnx2,
                                     "image": nm, "scene": scenes.get(nm), **row})
        n_half, n_float = prec.get("Half", 0), prec.get("Float", 0)
        wmb = prec.get("_weights_mb")
        print(f"  [{mode}] 상실 {nan_rate*100:.1f}%   유한 max 중앙값 "
              f"{absmax if absmax is None else f'{absmax:,.0f}'}   "
              f"텐서 Half {n_half} / Float {n_float}   "
              f"가중치 {wmb:,.0f} MiB" if wmb else "" + f"   로그 {logp}")
        if lat:
            print(f"        지연 p50 {lat['p50']:.1f} ms / p95 {lat['p95']:.1f} ms")
        res["modes"][mode] = {"nan_rate": nan_rate, "absmax_p50": absmax, "cos_ref": cstat,
                              "n_half_tensors": n_half, "n_float_tensors": n_float,
                              "weights_mib": wmb, "latency_ms": lat,
                              "build_log": logp}
        part["done"][mode] = res["modes"][mode]; part["cur"] = None; _psave()
        del eng, eng2

    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2))
    print(f"\n저장: {args.out}")
    if pi_f:
        with open(args.per_image, "w") as f:
            for row in part["rows"]:
                f.write(json.dumps(row) + "\n")
        print(f"이미지별: {args.per_image}")
    import shutil
    part_p.unlink(missing_ok=True)                      # 끝까지 마쳤다 — 진행 기록을 지운다
    if not args.plan_dir:                               # 공유 엔진 폴더(--plan_dir)는 남긴다 — 다른 측정이 다시 쓴다
        shutil.rmtree(plans, ignore_errors=True)

    m = res["modes"]
    print("\n" + "=" * 64)
    if "nan_rate" in m.get("fp16", {}) and "nan_rate" in m.get("strict", {}):
        a, b = m["fp16"]["nan_rate"], m["strict"]["nan_rate"]
        if b > 0.5 and a < 0.1:
            print("판정: **엄격에서만 상실** — TensorRT 기본 정책이 오버플로를 회피한다.")
            print("  → 주장을 축소하지 말고 **조건을 특정**할 것:")
            print("     '순수 fp16 경로에서 발생하며, TensorRT 기본 정책은 이를 우연히 회피한다.'")
            print("     같은 가중치가 런타임 설정에 따라 갈리므로 **여유 측정의 필요성은 커진다.**")
        elif a > 0.5:
            print("판정: **관행 설정에서도 상실** — 주장이 실제 배포 도구에서 성립한다.")
        else:
            print("판정: **둘 다 안전** — fp16 경로가 만들어지지 않았을 수 있다.")
            print("  빌드 로그에서 마지막 블록 레이어의 정밀도를 직접 확인할 것.")
    elif "nan_rate" in m.get("fp16", {}):
        a = m["fp16"]["nan_rate"]
        if a > 0.5:
            print("판정: **관행 설정(--fp16)에서 상실이 재현된다.** 빌더의 레이어별")
            print("  정밀도 선택이 이 오버플로를 막지 못한다. strict 조건은 '관행에서")
            print("  안전할 때'만 필요했으므로 빌드 실패해도 결론에 영향이 없다.")
        else:
            print("판정: 관행 설정에서 안전 — strict가 필요하나 빌드하지 못했다.")
    print("A100 PyTorch 기준값: baseline_v2 원본 해상도 94.8% 상실")
    print("=" * 64)


if __name__ == "__main__":
    main()
