"""개정 44: 운전 장면 프롬프트 — nuScenes 장면 설명에 고정 접두어. PartiPrompts.tsv와 같은 형식(Prompt 열)으로 세 파일을 만든다. 2026-11-30.

  평가  data/rev44/prompts_eval.tsv   DriveLM 검증 149개 장면 전부(DriveLM 파일의 장면 순서)
  진단  data/rev44/prompts_diag.tsv   DriveLM 학습 장면 설명(중복은 첫 장면만, 694개)에서 random.Random(0).sample 100개
  후보  data/rev44/prompts_cand.tsv   진단을 뺀 나머지에서 random.Random(1).sample 500개
사전 등록: 개요 개정 44. 생성 시드는 각 파일 안의 순번(1부터)이다.
"""
import csv, json, random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PREFIX = "A dashcam photo of a driving scene: "
OUT = ROOT / "data/rev44"


def descs(drivelm_json, name_desc, tok2name):
    seen, out = set(), []
    for tok in json.load(open(drivelm_json)):            # DriveLM 파일의 장면 순서
        d = name_desc[tok2name[tok]]
        if d not in seen:
            seen.add(d); out.append((tok2name[tok], d))
    return out


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t"); w.writerow(["Prompt", "Scene", "Description"])
        for name, d in rows:
            w.writerow([PREFIX + d, name, d])


if __name__ == "__main__":
    sc = json.load(open(ROOT / "data/nuscenes/v1.0-trainval/scene.json"))
    name_desc = {s["name"]: s["description"] for s in sc}; tok2name = {s["token"]: s["name"] for s in sc}
    ev = descs(ROOT / "data/QA_dataset_nus/v1_1_val_nus_q_only.json", name_desc, tok2name)
    tr = descs(ROOT / "data/QA_dataset_nus/v1_0_train_nus.json", name_desc, tok2name)
    assert len(ev) == 149 and not ({d for _, d in ev} & {d for _, d in tr}), (len(ev),)
    diag = random.Random(0).sample(tr, 100)
    rest = [r for r in tr if r not in diag]
    cand = random.Random(1).sample(rest, 500)
    OUT.mkdir(parents=True, exist_ok=True)
    for n, rows in (("eval", ev), ("diag", diag), ("cand", cand)):
        write(OUT / f"prompts_{n}.tsv", rows); print(n, len(rows), "예:", PREFIX + rows[0][1])
    print("학습 장면 설명(중복 제거)", len(tr), "· 진단∩후보", len(set(diag) & set(cand)))
