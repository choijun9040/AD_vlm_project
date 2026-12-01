#!/bin/bash
# 개정 44 사슬 감시 — 끝나지 않았는데 돌지 않는 사슬을 다시 건다(끝난 단계는 건너뛰고, 단계 안 연산 측정은 resume.py로 이어 간다).
# 로컬 watchdog_rev44.sh가 3분마다 부른다. 하루 6회까지 다시 걸고, 넘으면 멈춤으로 보고만 한다(같은 단계가 계속 실패하면 사람이 볼 것).
# GPU 프로세스는 끊지 않는다. 2026-11-30
cd /workspace/vlm_project_2; mkdir -p logs/steps
alive(){ local p; p=$(cat logs/rev44.pid 2>/dev/null) || return 1; [ -n "$p" ] && ps -o args= -p $p 2>/dev/null | grep -q "scripts/chains/rev44.sh"; }
last=$(grep -E "\[(시작|끝|건너뜀)\]|M=|실패|기다림" logs/rev44.log 2>/dev/null | tail -1 | cut -c1-110)
if grep -q "개정 44 사슬 끝" logs/rev44.log 2>/dev/null; then st="끝"
elif alive; then st="실행"
else
  cnt=logs/steps/restart_rev44_$(date +%Y%m%d).count; n=$(cat $cnt 2>/dev/null || echo 0)
  if [ "$n" -ge 6 ]; then st="**멈춤(오늘 재시작 $n회 — 사람이 볼 것)**"
  else
    echo $((n+1)) > $cnt
    (setsid nohup bash scripts/chains/rev44.sh >> logs/rev44.log 2>&1 < /dev/null & echo $! > logs/rev44.pid)
    echo "[$(date '+%F %T')] 감시가 다시 걸었다($((n+1))회째)" >> logs/rev44.log
    st="**재시작($((n+1)))**"
  fi
fi
echo "$(date '+%F %T') rev44:$st | $last"
