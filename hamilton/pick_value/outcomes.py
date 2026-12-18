"""Outcomes of the online picks as they would be with the exact punishes (12-11): for every pick whose next 120 frames
hold an unsafe blocked move or a missed attack that mkx/punish_table.py has an answer to, what had happened up to that
moment plus what the punish is worth. Out: run, decision index, dealt, taken (bars) for those picks, and the events."""
import sys, glob, json, os; sys.path.insert(0,"C:/Users/adain/mkx-bot-ab")
import numpy as np
from collections import Counter
from mkx import attack_props as P
from mkx.punish_table import PunishTable, OPTIONS
HZ=120; ND=3; S=os.path.dirname(os.path.abspath(__file__))+"/"
class M:
    def __init__(s,n): s.name=n
T=PunishTable("char_scorpion_a","Hellfire",[M(o.name) for o in OPTIONS[("char_scorpion_a","Hellfire")]])
FREE=(0x00,0x01,0x20,0x08,0x09,0x0A,0x0B)
def steady(a,w=8):
    n=len(a); p=np.concatenate([a,np.full(w,a[-1])]); return np.max(np.stack([p[i:n+i] for i in range(w+1)]),axis=0)
out=[]; ev=Counter(); EV=[]
for d in sorted(glob.glob("C:/Users/adain/mkx-bot/data/runs/*online*")):
    name=os.path.basename(d)
    try: meta=json.load(open(d+"/meta.json")); ch=[np.load(f) for f in sorted(glob.glob(d+"/chunk_*.npz"))]; raws=[c["raw"][:,:23] for c in ch]; frs=[c["frames"].astype(int) for c in ch]
    except Exception: continue
    if not str(meta.get("me","")).startswith("char_scorpion") or meta.get("variation")!="Hellfire" or not raws: continue
    raw=np.concatenate(raws); n=len(raw)
    if n<300 or raw.shape[1]<23: continue
    pos,r0=[],0
    for f,r in zip(frs,raws): pos.append(r0+np.concatenate([[0],np.cumsum(f)])[:-1]); r0+=len(r)
    pos=np.concatenate(pos)
    p=int(meta.get("player",0)); b,o=(1,9) if p==0 else (9,1); hc=19 if o==1 else 21
    ml,ol=steady(raw[:,b]),steady(raw[:,o]); dm,do=np.zeros(n),np.zeros(n); dm[1:]=np.maximum(0,ml[:-1]-ml[1:]); do[1:]=np.maximum(0,ol[:-1]-ol[1:]); cm,co=np.concatenate([[0],np.cumsum(dm)]),np.concatenate([[0],np.cumsum(do)])
    dr=np.diff(raw[:,0]); cont=np.ones(n,bool); cont[1:]=(dr>=1)&(dr<=15); tick=raw[:,0].astype(int)
    mk=(raw[:,b+5].astype(np.int64)>>8)&0xFF; ok=(raw[:,o+5].astype(np.int64)>>8)&0xFF; hh=raw[:,hc].astype(np.int64)&0xFFFFFFFF
    gap=np.abs(raw[:,b+3]-raw[:,o+3]); oz=raw[:,o+4]; bz=raw[:,b+4]; att=np.isin(ok,(0x52,0x53)); hk=np.where(att,hh,0); st=np.isin(mk,(0x4A,0x4B)); c_,t_=str(meta.get("opp_char")),meta.get("opp_trait")
    E=[]
    seg=np.zeros(n,int)
    for i in range(1,n): seg[i]=seg[i-1] if hk[i]==hk[i-1] and cont[i] and hk[i] else i
    i=1
    while i<n-5:                                       # unsafe moves the bot blocked
        if not(st[i] and not st[i-1]): i+=1; continue
        e=i; u=i
        while e<n-1 and st[e] and cont[e+1]:
            if e>i+1 and raw[e-1,b]-raw[e,b]>1e-4 and e-u>=2 and hk[e]: u=e
            e+=1
        q=next((x for x in (u,u-1,u-2) if hk[x]),None); i=e+1
        if q is None or st[e] or mk[e] in (0x46,0x42): continue
        s,h=seg[q],int(hk[q]); fa=P.free_after_block(c_,t_,h,tick[s],tick[u]); sn=P.stun_after_block(c_,t_,h,int(tick[u]-tick[s]))
        if fa is None or sn is None or fa[1] in ("loose","few","atleast"): continue
        w=fa[0]-(tick[u]+sn)
        if hk[e] and (hk[e]!=h or seg[e]!=s) and P.row(c_,t_,int(hk[e])) is not None: continue
        if w<7 or oz[e]>12: continue
        rk=T.ranked(int(w),float(gap[e]),crouching=ok[e]==0x53,life=float(ol[e]),meter=float(raw[e,b+1]),highs=P.high_share(c_,t_,h),his=(c_,h))
        if rk: E.append((e,rk[0][0],"block"))
    i=1
    while i<n-5:                                       # attacks of his that touched nobody
        if not(hk[i] and (hk[i]!=hk[i-1] or not cont[i])): i+=1; continue
        s=i; h=int(hk[i]); e=i
        while e<n-1 and hk[e]==h and cont[e+1]: e+=1
        i=max(e,i+1); mw=P.miss_window(c_,t_,h)
        if mw is None: continue
        a=int(np.searchsorted(tick[s:s+200],tick[s]+mw[1])+s)
        if a>=n-2 or a>=e or tick[a]-tick[s]>mw[1]+4: continue
        if np.isin(mk[s:a+1],(0x46,0x4A,0x4B,0x42,0x12)).any() or np.isin(ok[s:a+1],(0x46,0x4A,0x4B,0x12)).any() or mk[a] not in FREE or abs(bz[a])>2 or oz[a]>12: continue
        left=tick[s]+mw[0]-tick[a]
        if left<6: continue
        rk=T.ranked(int(left),float(gap[a]),lead=ND+1,crouching=ok[a]==0x53,life=float(ol[a]),meter=float(raw[a,b+1]),highs=P.high_share(c_,t_,h),his=(c_,h))
        if rk: E.append((a,rk[0][0]*.9,"miss"))
    E.sort(); 
    for x in E: ev[x[2]]+=1; EV.append((name,)+x)
    if not E: continue
    er=np.array([x[0] for x in E])
    for k,s in enumerate(pos):
        j=int(np.searchsorted(er,s+1))
        if j<len(E) and er[j]<=s+HZ and not (np.diff(raw[s:er[j]+1,0])>15).any() and not (np.diff(raw[s:er[j]+1,0])<0).any():
            e=er[j]; out.append((name,k,co[e]-co[s]+E[j][1]/100,cm[e]-cm[s]))
print("events",dict(ev),"picks changed",len(out),"mean worth",round(np.mean([x[2] for x in EV]),1))
np.savez_compressed(S+"adj.npz",run=np.array([x[0] for x in out]),k=np.array([x[1] for x in out]),D=np.array([x[2] for x in out],np.float32),T=np.array([x[3] for x in out],np.float32))
