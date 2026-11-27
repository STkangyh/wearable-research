import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import confusion_matrix
INK,SEC,MUT,GRID,BG="#0b0b0b","#52514e","#898781","#e1e0d9","#fcfcfb"
C={"logreg":"#2a78d6","lgbm":"#eb6834","BiGRU":"#1baf7a"}
cj=[f for f in fm.findSystemFonts() if "CJK" in f and "Sans" in f] or [f for f in fm.findSystemFonts() if "CJK" in f]
if cj: fm.fontManager.addfont(cj[0]); plt.rcParams["font.family"]=fm.FontProperties(fname=cj[0]).get_name()
tab=pd.read_csv("results_tabular.csv"); seq=pd.read_csv("results_seq.csv")
tasks=["2c W/S","3c W/NREM/REM","4c W/Light/Deep/REM","5c W/N1/N2/N3/REM"]
def k(task,model):
    d=pd.concat([tab,seq]); r=d[(d.task==task)&(d.model.str.startswith(model))]; return r.kappa.iloc[0]
df=pd.read_pickle("epoch_features.pkl"); df=df[df.y1!=7].reset_index(drop=True)
pt=pd.read_pickle("preds_tabular.pkl")
fig=plt.figure(figsize=(12,8.2),facecolor=BG)
gs=fig.add_gridspec(2,2,height_ratios=[1.15,1],width_ratios=[1.35,1],hspace=0.42,wspace=0.25)
def style(a):
    a.set_facecolor(BG); [a.spines[s].set_visible(False) for s in ("top","right")]
    for s in ("left","bottom"): a.spines[s].set_color(MUT)
    a.tick_params(colors=SEC,labelsize=9)
# (a) kappa
a=fig.add_subplot(gs[0,0]); style(a); x=np.arange(len(tasks)); w=0.24
for i,(m,lab) in enumerate([("logreg","Logistic reg."),("lgbm","LightGBM"),("BiGRU","BiGRU")]):
    v=[k(t,m) for t in tasks]
    a.bar(x+(i-1)*w,v,w*0.9,color=C[m],label=lab,zorder=2)
    for xi,vi in zip(x,v): a.text(xi+(i-1)*w,vi+0.012,f"{vi:.2f}",ha="center",fontsize=7.5,color=SEC)
ceil=[k(t,"scorer2") for t in tasks]
for xi,c in zip(x,ceil):
    a.plot([xi-1.5*w,xi+1.5*w],[c,c],color=INK,lw=1.4,zorder=3)
from matplotlib.lines import Line2D
a.set_xticks(x); a.set_xticklabels([t.replace(" ","\n",1) for t in tasks],fontsize=9)
a.set_ylim(0,1.05); a.set_ylabel("Cohen's κ (LOSO)",color=SEC)
a.grid(axis="y",color=GRID,lw=0.6,zorder=0); hh,ll=a.get_legend_handles_labels(); hh.append(Line2D([],[],color=INK,lw=1.4)); ll.append("채점자 간 일치 (ceiling)")
a.legend(hh,ll,frameon=False,fontsize=8.5,ncol=4,loc="lower left",bbox_to_anchor=(0,1.0),handlelength=1.4,columnspacing=1.0)
a.set_title("IMU-only sleep staging 성능 (sub-019 ↔ sub-020)",loc="left",fontsize=11,color=INK,pad=26)
# (b) confusion
b=fig.add_subplot(gs[0,1]); names=["W","N1","N2","N3","REM"]; mp={1:0,2:4,3:1,4:2,5:3}
cm=confusion_matrix(df.y1.map(mp),pt[("5c W/N1/N2/N3/REM","lgbm")]); cmn=cm/cm.sum(1,keepdims=True)
cmap=LinearSegmentedColormap.from_list("b",["#f3f7fd","#86b6ef","#2a78d6","#104281"])
b.imshow(cmn,cmap=cmap,vmin=0,vmax=1)
for i in range(5):
    for j in range(5): b.text(j,i,f"{cmn[i,j]*100:.0f}",ha="center",va="center",fontsize=9,color="white" if cmn[i,j]>0.45 else INK)
b.set_xticks(range(5)); b.set_yticks(range(5)); b.set_xticklabels(names); b.set_yticklabels(names)
b.set_xlabel("예측",color=SEC); b.set_ylabel("정답 (scorer1)",color=SEC); b.tick_params(colors=SEC,labelsize=9,length=0)
[b.spines[s].set_visible(False) for s in b.spines]
b.set_title("LightGBM 5-class confusion (행 기준 %)",loc="left",fontsize=11,color=INK)
# (c) hypnogram
c=fig.add_subplot(gs[1,:]); style(c)
mp4={1:0,2:3,3:1,4:1,5:2}; yl={0:3,3:2,1:1,2:0}   # W top, REM, Light, Deep bottom
s=df[(df["sub"]=="sub-020")&(df.ses==1)]; h=(s.onset/3600).to_numpy()
p=pt[("4c W/Light/Deep/REM","lgbm")][s.index]
c.step(h,s.y1.map(mp4).map(yl)+0.06,where="post",color=INK,lw=1.3,label="정답 (scorer1)")
c.step(h,pd.Series(p).map(yl)-0.06,where="post",color=C["lgbm"],lw=1.1,label="LightGBM 예측")
c.set_yticks([0,1,2,3]); c.set_yticklabels(["Deep (N3)","Light (N1+N2)","REM","W"])
c.set_xlabel("recording 시작 후 시간 (h)",color=SEC); c.grid(axis="y",color=GRID,lw=0.6)
c.legend(frameon=False,fontsize=9,ncol=2,loc="upper center",bbox_to_anchor=(0.5,1.13))
from sklearn.metrics import cohen_kappa_score
kk=cohen_kappa_score(s.y1.map(mp4),p)
c.set_title(f"sub-020 ses-001, 4-class (이 밤 κ={kk:.2f})",loc="left",fontsize=11,color=INK)
fig.savefig("sleep_staging_baseline.png",dpi=160,bbox_inches="tight",facecolor=BG)
