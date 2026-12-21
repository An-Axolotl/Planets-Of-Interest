"""Stage A: emulate calibrated NIR photometry (Ks, J-Ks, H-Ks) from composite features.
Labels: 2MASS (bright, Ks<12.5) + VISTA Carina survey (fainter). Spatially blocked CV."""
import numpy as np, pandas as pd, lightgbm as lgb, json
df=pd.read_parquet('work/master.parquet')
FEAT=[c for c in ['bgR','bgG','bgB']+[f'p{i}{c}' for i in range(5) for c in 'RGB']+['wR','wG','wB','nwing','nsat','iso16','iso32','iso64','iso128','cR','cG','cB','pkR','pkG','pkB','L3','L8','ringfrac','bgstd','a','b','npix','peakL','rhalf','f3R','f3G','f3B','f6R','f6G','f6B']]
for ch in 'RGB':
    df['lf6'+ch]=np.log10(np.clip(df['f6'+ch],1,None)); df['lL8']=np.log10(np.clip(df.L8,1,None))
df['wcol1']=np.log10(df.wR/df.wB); df['wcol2']=np.log10(df.wG/df.wB)
df['pcol1']=(df.p2R-df.p2B)/(df.p2R+df.p2G+df.p2B+1); df['pcol2']=(df.p3R-df.p3B)/(df.p3R+df.p3G+df.p3B+1)
FEAT+=['lf6R','lf6G','lf6B','lL8','wcol1','wcol2','pcol1','pcol2']
# combined NIR label
K=np.where(df.tm_Kmag<12.5,df.tm_Kmag,df.vc_Ksmag); J=np.where(df.tm_Kmag<12.5,df.tm_Jmag,df.vc_Jmag); Hh=np.where(df.tm_Kmag<12.5,df.tm_Hmag,df.vc_Hmag)
df['K']=K; df['JK']=J-K; df['HK']=Hh-K
blk=(df.col//(45680/6)).astype(int)*10+(df.row//(28406/4)).astype(int)
df['blk']=blk; fold=(((blk//10)*4+blk%10)%5).values
res={}
P={'objective':'regression_l1','learning_rate':0.05,'num_leaves':127,'min_data_in_leaf':50,'feature_fraction':0.8,'bagging_fraction':0.8,'bagging_freq':1,'verbose':-1,'num_threads':16}
for tgt in ['K','JK','HK']:
    m=np.isfinite(df[tgt]).values&np.isfinite(df.p0R).values
    oof=np.full(len(df),np.nan)
    for k in range(5):
        tr=m&(fold!=k); te=m&(fold==k)
        mdl=lgb.train(P,lgb.Dataset(df.loc[tr,FEAT],df.loc[tr,tgt]),600)
        oof[te]=mdl.predict(df.loc[te,FEAT])
    e=oof[m]-df.loc[m,tgt].values
    res[tgt]={'n':int(m.sum()),'mae':float(np.median(abs(e))),'rmse_rob':float(1.4826*np.median(abs(e-np.median(e))))}
    for lo,hi in [(6,10),(10,12),(12,14),(14,16),(16,18)]:
        sel=(df.K.values[m]>=lo)&(df.K.values[m]<hi)
        if sel.sum(): res[tgt][f'K{lo}-{hi}']=[int(sel.sum()),float(1.4826*np.median(abs(e[sel]-np.median(e[sel]))))]
    print(tgt,res[tgt],flush=True)
    full=lgb.train(P,lgb.Dataset(df.loc[m,FEAT],df.loc[m,tgt]),600); full.save_model(f'work/phot_{tgt}.txt')
    df['pred_'+tgt]=full.predict(df[FEAT]); df['oof_'+tgt]=oof
json.dump(res,open('work/phot_cv.json','w'),indent=1)
df[['pred_K','pred_JK','pred_HK','oof_K','oof_JK','oof_HK','K','JK','HK','blk']+['wcol1','wcol2','pcol1','pcol2','lf6R','lf6G','lf6B','lL8']].to_parquet('work/phot_pred.parquet')
