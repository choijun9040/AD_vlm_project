#!/bin/bash
# 로컬 감시기(개정 44) — 3분마다 A100에 접속해 서버 감시(scripts/chains/rev44_supervise.sh)를 부른다. 이 대화와 무관하게 돈다(setsid nohup).
# 서버가 재부팅되어 사슬·감시가 모두 사라져도 다음 호출에서 사슬을 다시 건다. 접속 주소는 logs/rev44_host(git 제외)에 "-p 포트 user@주소".
# 멈추기: touch logs/watchdog_rev44.stop   2026-11-30
cd /home/cj/workspace/vlm_project_2
echo $$ > logs/watchdog_rev44.pid
H=$(cat logs/rev44_host); fail=0
while :; do
  out=$(timeout 60 ssh -o ConnectTimeout=20 -o BatchMode=yes $H 'bash /workspace/vlm_project_2/scripts/chains/rev44_supervise.sh' 2>/dev/null | grep -E "^20[0-9]{2}-" | tail -1)
  if [ -n "$out" ]; then
    [ $fail -gt 0 ] && echo "$(date '+%F %T') 접속 회복 (실패 $fail회 뒤)"
    fail=0; echo "$out"
    echo "$out" | grep -q "rev44:끝" && { echo "$(date '+%F %T') 사슬 끝 — 감시 끝"; exit 0; }
  else
    fail=$((fail+1)); echo "$(date '+%F %T') **접속 실패 $fail회째**"
  fi
  [ -f logs/watchdog_rev44.stop ] && { echo "$(date '+%F %T') 멈춤 파일 — 끝"; exit 0; }
  sleep 180
done
