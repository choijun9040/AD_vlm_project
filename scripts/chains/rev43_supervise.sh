#!/bin/bash
# 개정 43 사슬 감시 — 끝나지 않았는데 돌지 않는 사슬을 다시 건다(사슬은 끝난 단계를 건너뛰고, 단계 안은 resume.py로 이어 간다).
# supervise.sh가 3분마다 부른다(로컬 watchdog_local.sh). 하루 4회까지 다시 걸고, 넘으면 멈춤으로 보고만 한다.
# GPU 프로세스는 절대 끊지 않는다(이 서버는 MPS — 하나를 끊으면 전부 정리된다). 2026-11-16
cd /workspace/vlm_project_2; mkdir -p logs/steps
. scripts/chains/rev43_lib.sh
alive(){ local p; p=$(cat logs/$1.pid 2>/dev/null) || return 1; [ -n "$p" ] && ps -o args= -p $p 2>/dev/null | grep -q "scripts/chains/$1.sh"; }
line=""
for c in rev43 rev43b rev43d rev43c; do                        # FLUX(rev43c)는 맨 뒤 — 대기 조건이 앞 사슬의 완료라서
  if complete43 $c; then line="$line $c:끝"; continue; fi
  if alive $c; then line="$line $c:실행"; continue; fi
  cnt=logs/steps/restart_${c}_$(date +%Y%m%d).count; n=$(cat $cnt 2>/dev/null || echo 0)
  if [ "$n" -ge 4 ]; then line="$line $c:**멈춤(오늘 재시작 $n회 — 사람이 볼 것)**"; continue; fi
  echo $((n+1)) > $cnt
  (setsid nohup bash scripts/chains/$c.sh >> logs/$c.log 2>&1 < /dev/null & echo $! > logs/$c.pid)
  echo "[$(date '+%F %T')] 감시가 다시 걸었다($((n+1))회째)" >> logs/$c.log
  line="$line $c:**재시작($((n+1)))**"
done
echo "rev43:$line"
