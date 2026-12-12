import re,json,html
D="/home/cj/workspace/vlm_project_2/presentation/deck/project/slides/"
main=["cover","toc","bg","loss","contrib","prior","flow","diag","rr","tool","setup","overview","r-sdxl","q-sdxl","r-flux","q-flux","r-vlm","qwen-fig","r-deploy","r-auto","concl","end"]
t=10
for sid in main:
    f=D+sid+".html"; s=open(f).read(); m=re.search(r"<aside>(.*?)</aside>",s,re.S)
    if not m: continue
    n=html.unescape(m.group(1)).strip()
    mm=re.match(r"\(약 (?:(\d+)분)? ?(?:(\d+)초)?\)",n)
    if not mm: continue
    t+=int(mm.group(1) or 0)*60+int(mm.group(2) or 0)
    n=re.sub(r"\s*— 누적 \d+분( \d+초)?","",n).strip()+f" — 누적 {t//60}분"+(f" {t%60}초" if t%60 else "")
    open(f,"w").write(s[:m.start(1)]+html.escape(n,quote=False)+s[m.end(1):])
print("마지막 누적",t//60,"분",t%60,"초")
