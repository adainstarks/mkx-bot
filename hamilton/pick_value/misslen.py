"""How long his missed attacks last, against the game's own 'miss' number. python misslen.py RUNS_DIR OUT N"""
import sys, glob, json, os
sys.path.insert(0, "C:/Users/adain/mkx-bot-ab"); sys.path.insert(0, "pkg")
import numpy as np
from collections import Counter, defaultdict
from multiprocessing import Pool
from mkx import attack_props as P
ATK=(0x52,0x53)
def one(d):
    try:
        meta=json.load(open(d+"/meta.json")); fs=sorted(glob.glob(d+"/chunk_*.npz")); out=[]
        if not fs: return []
        on="online" in os.path.basename(d); p=int(meta.get("player",0)); b,o=(1,9) if p==0 else (9,1); hc=21 if o==9 else 19
        ch,tr=str(meta.get("opp_char") or ""),meta.get("opp_trait")
        for f in fs:
            raw=np.load(f)["raw"]; fr=raw[:,0]; ow=raw[:,o+5].astype(int); ok=(ow>>8)&0xFF; bk=(raw[:,b+5].astype(int)>>8)&0xFF; h=raw[:,hc].astype(np.int64)&0xFFFFFFFF
            n=len(raw); i=1
            while i<n:
                if ok[i] in ATK and h[i] and (ok[i-1] not in ATK or h[i-1]!=h[i]):
                    j=i
                    while j<n and ok[j] in ATK and h[j]==h[i]: j+=1
                    if j<n and fr[j]>fr[i]:
                        r=P.row(ch,tr,int(h[i]))
                        if r is not None and r.miss>0:
                            seg=bk[i:min(n,j+2)]; touched=np.isin(seg,(0x46,0x4A,0x4B,0x42,0x12)).any() or (np.diff(raw[i:j+1,b])<-.002).any()
                            hurt=ok[j] in (0x46,0x42,0x62,0x4A,0x4B)
                            if not touched and not hurt:
                                out.append((ch[5:-2] if ch.startswith("char_") else ch, P.digit(tr), int(h[i]), int(fr[j]-fr[i]), r.miss, r.start, r.end, int(ok[j] in ATK), int(on), int(ok[j]), float(abs(raw[i,b+3]-raw[i,o+3])), r.reach))
                    i=j
                else: i+=1
        return out
    except Exception as e: return []
if __name__=="__main__":
    root,outp,N=sys.argv[1],sys.argv[2],int(sys.argv[3])
    R=sorted(glob.glob(root+"/12*")); on=[r for r in R if "online" in r]; cp=[r for r in R if "online" not in r]
    cp=[cp[i] for i in np.linspace(0,len(cp)-1,min(N,len(cp))).astype(int)]
    with Pool(8) as p: got=[x for g in p.imap_unordered(one,on+cp,chunksize=8) for x in g]
    json.dump(got,open(outp,"w")); print(len(on),len(cp),len(got))
    A=[g for g in got if not g[7]]; D=defaultdict(list)
    for g in A: D[(g[0],g[1],g[2])].append(g[3]-g[4])
    C=Counter(min(15,max(-15,g[3]-g[4])) for g in A); T=sum(C.values()); print("segments that end free",T,{k:round(v/T,3) for k,v in sorted(C.items(),key=lambda t:-t[1])[:12]})
    C=Counter(min(15,max(-15,g[3]-g[4])) for g in A if g[8]); T=sum(C.values()); print("online",T,{k:round(v/T,3) for k,v in sorted(C.items(),key=lambda t:-t[1])[:12]})
    ex=[(k,np.median(v),np.mean(np.abs(np.array(v)-np.median(v))<=1),len(v)) for k,v in D.items() if len(v)>=8]
    print("moves with 8+",len(ex),"median 0:",sum(m==0 for _,m,_,_ in ex),"within 1:",sum(abs(m)<=1 for _,m,_,_ in ex)); 
