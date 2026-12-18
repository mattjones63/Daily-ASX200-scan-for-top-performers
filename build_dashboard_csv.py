import pandas as pd, yfinance as yf, json, datetime as dt
import glob,sys
R='/mnt/project-files/runs/'
D=sys.argv[1] if len(sys.argv)>1 else sorted(glob.glob(R+'summary_*.json'))[-1][-15:-5]
OUT=sys.argv[2] if len(sys.argv)>2 else R
d=pd.read_csv(R+f'confluence_all_{D}.csv')
s=json.load(open(R+f'summary_{D}.json'))
d['breakout']=d.breakout.map({True:'Yes',False:'No'})
d.insert(0,'rank',range(1,len(d)+1))
d['name']=d.name.str.title()
for k,lab in [('ribbon','Ribbon'),('avwap','AVWAP'),('rsi','RSI'),('macd','MACD'),('cmf_obv','CMF+OBV')]:
    d['sig_'+k]=d.signals.fillna('').str.split(', ').apply(lambda x: int(lab in x))
d['sector']='';d['earnings_exdiv_10d']='';d['notes']=''
asof=pd.Timestamp(s['asof'])
for i in d.index[:15]:
    c=d.at[i,'code']; t=yf.Ticker(c+'.AX')
    try: d.at[i,'sector']=t.info.get('sector','') or ''
    except Exception as e: pass
    try:
        dv=t.dividends; flag='None found (est.)'
        if len(dv):
            for x in dv.index:
                p=pd.Timestamp(x.date())+pd.DateOffset(years=1)
                if asof<=p<=asof+pd.Timedelta(days=14): flag=f'Ex-div est. ~{p.date()}'
        d.at[i,'earnings_exdiv_10d']=flag
    except Exception: d.at[i,'earnings_exdiv_10d']='Unknown'
    r=d.loc[i]; n=[]
    if r.breakout=='Yes': n.append(f'Breakout: new 20-day high on {r.vol_ratio}x volume')
    elif r.vol_ratio>=1.5: n.append(f'{r.vol_ratio}x volume')
    if r.rsi>70: n.append(f'RSI {r.rsi}, above the band')
    if r.pct_above_avwap>=25: n.append(f'{r.pct_above_avwap:.0f}% above AVWAP, extended')
    if r.pct_off_52w_high<=-20: n.append(f'{-r.pct_off_52w_high:.0f}% below 52w high')
    elif r.pct_off_52w_high>=-1: n.append('At/near 52w high')
    d.at[i,'notes']=', '.join(n)
cols='rank,code,name,close,score,signals,breakout,vol_ratio,rsi,pct_above_avwap,avwap_anchor,turnover_m,pct_off_52w_high,sector,earnings_exdiv_10d,notes,sig_ribbon,sig_avwap,sig_rsi,sig_macd,sig_cmf_obv'.split(',')
d[cols].to_csv(OUT+f'confluence_{D}.csv',index=False)
x=s['xjo']
sk='; '.join(f'{c} ({w})' for c,w in s['skipped'])
pd.DataFrame([dict(data_date=s['asof'],xjo_close=x['close'],xjo_ema200=x['ema200'],regime=x['regime'],
  pct_above_ema200=round((x['close']/x['ema200']-1)*100,1),breadth_pct_above_200ema=s['breadth_above_200ema'],
  stocks_scored=s['scored'],skipped=sk)]).to_csv(OUT+f'market_{D}.csv',index=False)
print(d[cols].head(15)[['code','sector','breakout','earnings_exdiv_10d','notes']].to_string())
