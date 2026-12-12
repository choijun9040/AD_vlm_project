import numpy as np, json
from PIL import Image
Image.MAX_IMAGE_PIXELS=None
T="/home/cj/workspace/vlm_project_2/presentation/deck/tools/out/"
o=json.load(open("/home/cj/workspace/vlm_project_2/presentation/deck/project/deck.json"))["order"]
for f in ("all.png","stress5.png"):
    a=np.asarray(Image.open(T+f).convert("L")).astype(int); worst=[]; rows=[]
    for k,sid in enumerate(o):
        s=a[k*1080:(k+1)*1080]; r=np.where((np.abs(s[136:975,250:1670]-252)>14).any(axis=1))[0]
        b=(136+r[-1]) if len(r) else 0
        if b>968: worst.append(f"{k+1}:{sid}:{b}")
        if "punch fix" in open(f"/home/cj/workspace/vlm_project_2/presentation/deck/project/slides/{sid}.html").read():
            band=s[856:871,80:1840]
            if (np.abs(band-252)>14).any(): worst.append(f"{k+1}:{sid}:띠 위 겹침")
        if f=="all.png" and k<22 and len(r): rows.append(f"{k+1}:{sid} 위{r[0]} 아래{839-r[-1]}")
    print(f,"넘침:",worst or "없음")
    if rows: print("  "+" | ".join(rows))
im=Image.open(T+"all.png"); sheet=Image.new("RGB",(4*480,6*270),"white")
for k in range(22): sheet.paste(im.crop((0,k*1080,1920,(k+1)*1080)).resize((480,270)),((k%4)*480,(k//4)*270))
sheet.save(T+"main20.png")
