"""Stage B: Teff / A0 / logg regression (labels Gaia DR3 GSP-Phot; validated vs Gaia-ESO spectroscopy).
Stage C: stellar-type classifier with labels from NASA Chandra (X-ray young stars), Herschel/WISE (IR excess),
spectroscopic/photometric OB catalogues, Gaia parallax (foreground) and Gaia giants (background)."""
import numpy as np, pandas as pd, lightgbm as lgb, json, warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import confusion_matrix, classification_report, f1_score
df=pd.read_parquet('work/master.parquet'); ph=pd.read_parquet('work/phot_pred.parquet')
for c in ph.columns: df[c]=ph[c].values
FEAT=['bgR','bgG','bgB']+[f'p{i}{c}' for i in range(5) for c in 'RGB']+['wR','wG','wB','nwing','nsat','iso16','iso32','iso64','iso128','cR','cG','cB','pkR','pkG','pkB','L3','L8','ringfrac','bgstd','a','b','npix','peakL','rhalf','wcol1','wcol2','pcol1','pcol2','lf6R','lf6G','lf6B','lL8','pred_K','pred_JK','pred_HK']
fold=(((df.blk//10)*4+df.blk%10)%5).values
from scipy.spatial import cKDTree
xy=np.c_[df.col,df.row]; tr_all=cKDTree(xy)
df['dens100']=tr_all.query_ball_point(xy,100,return_length=True)
df['dens400']=tr_all.query_ball_point(xy,400,return_length=True)/16.
br=(df.pred_K<12.5).values; tb=cKDTree(xy[br])
df['densB']=tb.query_ball_point(xy,1500,return_length=True)
FEAT+=['dens100','dens400','densB']
P={'learning_rate':0.05,'num_leaves':63,'min_data_in_leaf':30,'feature_fraction':0.8,'bagging_fraction':0.8,'bagging_freq':1,'verbose':-1,'num_threads':16}
out={}
# ---- Stage B regressions
df['logTeff_lab']=np.where(np.isfinite(df.mo_Teff),np.log10(df.mo_Teff),np.where(np.isfinite(df.ob_logTeff),df.ob_logTeff,np.log10(df.g_Teff))); df['A0_lab']=df.g_A0; df['logg_lab']=df.g_logg
for tgt in ['logTeff_lab','A0_lab','logg_lab']:
    m=np.isfinite(df[tgt]).values&np.isfinite(df.p0R).values
    oof=np.full(len(df),np.nan)
    for k in range(5):
        tr=m&(fold!=k); te=m&(fold==k)
        mdl=lgb.train({**P,'objective':'regression_l1'},lgb.Dataset(df.loc[tr,FEAT],df.loc[tr,tgt]),500)
        oof[te]=mdl.predict(df.loc[te,FEAT])
    e=(oof-df[tgt].values)[m]
    out[tgt]={'n':int(m.sum()),'robust_sigma':float(1.4826*np.median(abs(e-np.median(e)))),'bias':float(np.median(e))}
    print(tgt,out[tgt],flush=True)
    full=lgb.train({**P,'objective':'regression_l1'},lgb.Dataset(df.loc[m,FEAT],df.loc[m,tgt]),500); full.save_model(f'work/reg_{tgt}.txt')
    df['pred_'+tgt.replace('_lab','')]=full.predict(df[FEAT]); df['oof_'+tgt.replace('_lab','')]=oof
# spectroscopic check (Gaia-ESO, Morel+2022, NGC 3293 B stars)
mo=np.isfinite(df.mo_Teff)
if mo.sum():
    e=df.loc[mo,'oof_logTeff']-np.log10(df.loc[mo,'mo_Teff'])
    eg=np.log10(df.loc[mo,'g_Teff'])-np.log10(df.loc[mo,'mo_Teff'])
    out['gaia_vs_morel']={'n':int(np.isfinite(eg).sum()),'median_dlogT':float(np.nanmedian(eg))}
    print('Gaia GSP-Phot vs spectroscopy',out['gaia_vs_morel'])
    out['morel_check']={'n':int(mo.sum()),'median_dlogT':float(np.median(e)),'robust_sigma':float(1.4826*np.median(abs(e-np.median(e))))}
    print('Morel spectroscopic check',out['morel_check'])
# ---- Stage C labels
lab=np.full(len(df),-1)
fg=(df.g_Plx/df.g_e_Plx>5)&(df.g_Plx>0.6)                  # d < 1.7 kpc foreground
bgG=(df.g_logg<3.3)&(df.g_Teff<5500)&(df.g_Plx<0.3)         # background red giants
member=(df.hr_Prob>0.7)|(df.cg_proba>0.7)
xray=df.in_xgum31|df.in_x3293
w12=df.W1mag-df.W2mag; w23=df.W2mag-df.W3mag; we=(df.e_W1mag<0.1)&(df.e_W2mag<0.1)
kw2=df.tm_Kmag-df.W2mag
irx=(df.in_herschel|((w12>0.5)&we&(w23>1.5))|((kw2>1.2)&((df.tm_Hmag-df.tm_Kmag)<1.5)&(df.e_W2mag<0.1)))
ob=(df.ob_logTeff>4.0)|(df.mo_Teff>10000)
ext=(df.rhalf>3.0)&(df.nsat==0)&(df.a/df.b<3)&(df.npix>60)   # resolved, non-saturated
tq=(df.JK-df.HK)-1.70*df.HK
vxs=(tq<-0.2)&(df.HK>0.3)&(df.K<16)&np.isfinite(tq)          # VISTA/2MASS near-IR excess (reddening-free Q)
rng=np.random.default_rng(0)
fieldc=(tq>-0.05)&df.K.between(11,16.5)&~(xray|member|irx|ob|fg|bgG)&np.isfinite(df.p0R)
fidx=np.flatnonzero(fieldc.values); fidx=rng.choice(fidx,min(60000,len(fidx)),replace=False)
lab[fidx]=5; lab[fg]=0; lab[bgG]=1; lab[(xray|member)&~fg]=2; lab[(irx|vxs)&~fg]=3; lab[ob&~fg]=4
CL=['foreground dwarf','background giant','young PMS star (X-ray/member)','YSO with IR excess','OB / massive star','field star (normal colours)']
y=lab; m=(y>=0)&np.isfinite(df.p0R).values
print('label counts',{CL[i]:int(((y==i)&m).sum()) for i in range(6)})
wts=np.ones(len(df)); 
for i in range(6): wts[(y==i)&m]=1.0/np.sqrt(((y==i)&m).sum())
oof=np.full((len(df),6),np.nan)
for k in range(5):
    tr=m&(fold!=k); te=m&(fold==k)
    mdl=lgb.train({**P,'objective':'multiclass','num_class':6},lgb.Dataset(df.loc[tr,FEAT],y[tr],weight=wts[tr]),400)
    oof[te]=mdl.predict(df.loc[te,FEAT])
pr=oof[m].argmax(1)
out['classifier']={'confusion':confusion_matrix(y[m],pr).tolist(),'macroF1':float(f1_score(y[m],pr,average='macro')),
   'report':classification_report(y[m],pr,target_names=CL,output_dict=True)}
print(classification_report(y[m],pr,target_names=CL)); print(confusion_matrix(y[m],pr))
full=lgb.train({**P,'objective':'multiclass','num_class':6},lgb.Dataset(df.loc[m,FEAT],y[m],weight=wts[m]),400); full.save_model('work/cls.txt')
Pc=full.predict(df[FEAT])
for i in range(6): df[f'P{i}']=Pc[:,i]
for i in range(6): df[f'O{i}']=oof[:,i]
df['cls']=Pc.argmax(1); df['label']=y; df['ext_flag']=ext
imp=dict(sorted(zip(FEAT,full.feature_importance('gain').round()),key=lambda x:-x[1])[:15]); out['top_features']={k:float(v) for k,v in imp.items()}
print(imp)
json.dump(out,open('work/class_cv.json','w'),indent=1,default=float)
keep=['ra','dec','col','row','pred_K','pred_JK','pred_HK','pred_logTeff','pred_A0','pred_logg','P0','P1','P2','P3','P4','P5','O0','O1','O2','O3','O4','O5','cls','label','ext_flag','nsat','rhalf','a','b','npix','bgR','bgG','bgB','wcol1','wcol2','pcol1','pcol2','in_xgum31','in_x3293','in_herschel','in_wiseyso','in_gaia','in_vista','in_2mass','g_Plx','g_Teff','tm_Kmag','vc_Ksmag','W1mag','W2mag','W3mag','iso64','L8','p0R','p0G','p0B','dens100','dens400','densB','oof_logTeff','oof_A0','mo_Teff','ob_logTeff','g_A0','g_logg','hr_Prob','cg_proba','oof_JK','oof_HK','oof_K','K','JK','HK']
df[keep].to_parquet('work/classified.parquet')
