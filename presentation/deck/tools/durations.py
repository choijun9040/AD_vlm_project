import re,html
D="/home/cj/workspace/vlm_project_2/presentation/deck/project/slides/"
main=["cover","toc","bg","loss","contrib","prior","flow","diag","rr","tool","setup","overview","r-sdxl","q-sdxl","r-flux","q-flux","r-vlm","qwen-fig","r-deploy","r-auto","concl","end"]
for sid in main:
    p=D+sid+".html"; s=open(p).read(); m=re.search(r"<aside>(.*?)</aside>",s,re.S)
    if not m: continue
    n=html.unescape(m.group(1)).strip()
    if not n.startswith("(약"): continue
    body=re.sub(r"^\(약[^)]*\)\s*","",n); body=re.sub(r"\s*— 누적.*$","",body)
    L=len(re.sub(r"\s","",body)); sec=max(20,int(round(L/5.2/5.0))*5)
    lab=f"{sec//60}분 {sec%60}초" if sec>=60 and sec%60 else (f"{sec//60}분" if sec>=60 else f"{sec}초")
    open(p,"w").write(s[:m.start(1)]+html.escape(f"(약 {lab}) "+body,quote=False)+s[m.end(1):])
