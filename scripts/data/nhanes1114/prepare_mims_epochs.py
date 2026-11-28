"""Build 5-minute MIMS epochs for NHANES 2011-2014 from the CDC minute-level files.

Inputs (downloaded into data/raw/nhanes1114/ if missing):
    DEMO_G/H.xpt, PAXHD_G/H.xpt, PAXMIN_G/H.xpt (PAXMIN is ~17 GB in total)

Minute rules:
    intensity = PAXMTSM (MIMS units/min); a minute is valid when PAXMTSM >= 0 and PAXQFM == 0
    wear      = PAXPREDM in {1 (wake wear), 2 (sleep wear)}

Epoch rules (same as the 2003-2006 pipeline):
    monitor days 2-8, clock-aligned 5-minute epochs (7 x 288)
    x = mean MIMS over valid wear minutes, wear_fraction = valid wear minutes / 5, m = wear_fraction >= 0.2

Outputs:
    data/processed/nhanes1114_mims/cdc_page13_inputs.npz   input of prepare_mims_activity_parquet.py
    data/processed/nhanes1114_mims/qc/                     cohort counts, hourly profiles and the weekly figure
    data/interim/nhanes1114_mims/                          minute-level memory-mapped arrays (large, reusable)

Usage (from the repository root):
    python scripts/data/nhanes1114/prepare_mims_epochs.py
    python scripts/data/nhanes1114/prepare_mims_epochs.py --plot-only

Extra dependencies: requests, numba.
choi_wear() ports actigraph.sleepr apply_choi_ (GPL >= 2). It is only used for the
activity-count variant and is not applied to the CDC MIMS data.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import requests,hashlib,json,time,warnings
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[3]
DATA=ROOT/'data'/'raw'/'nhanes1114';DATA.mkdir(parents=True,exist_ok=True)
DER=ROOT/'data'/'interim'/'nhanes1114_mims';DER.mkdir(parents=True,exist_ok=True)
NPZ_DIR=ROOT/'data'/'processed'/'nhanes1114_mims';NPZ_DIR.mkdir(parents=True,exist_ok=True)
LOCAL=DATA


# Wear detection and 5-minute aggregation.
import numpy as np
from numba import njit

@njit(cache=True)
def _runs(state):
    n=len(state)
    starts=np.empty(n,np.int32);ends=np.empty(n,np.int32);vals=np.empty(n,np.int8)
    k=0;i=0
    while i<n:
        j=i+1
        while j<n and state[j]==state[i]:j+=1
        starts[k]=i;ends[k]=j;vals[k]=state[i];k+=1;i=j
    return starts[:k],ends[:k],vals[:k]

@njit(cache=True)
def choi_wear(x,spike_max=np.inf,spike_tolerance=2):
    """Choi non-wear detection (90-min window, 30-min flanks), ported from actigraph.sleepr.

    Applied to the whole recording before splitting into days. Missing values end a bout.
    Defaults follow actigraph.sleepr: no upper count limit, spike tolerance of 2 minutes.
    """
    state=np.empty(len(x),np.int8)
    for i in range(len(x)):
        if not np.isfinite(x[i]) or x[i]<0:state[i]=2
        elif x[i]==0:state[i]=0
        else:state[i]=1
    a,b,v=_runs(state)
    for j in range(len(a)):
        if v[j]==0 and b[j]-a[j]<spike_tolerance:
            for i in range(a[j],b[j]):state[i]=1
    a,b,v=_runs(state)
    for j in range(1,len(a)-1):
        if v[j]!=1 or b[j]-a[j]>spike_tolerance:continue
        if v[j-1]!=0 or v[j+1]!=0:continue
        if b[j-1]-a[j-1]<30 or b[j+1]-a[j+1]<30:continue
        allowed=True
        for i in range(a[j],b[j]):
            if x[i]>spike_max:allowed=False
        if allowed:
            for i in range(a[j],b[j]):state[i]=0
    a,b,v=_runs(state)
    wear=np.isfinite(x)&(x>=0)
    for j in range(len(a)):
        if v[j]==0 and b[j]-a[j]>=90:
            for i in range(a[j],b[j]):wear[i]=False
    return wear

def epochs(values,valid,wear):
    """Aggregate minutes into 5-minute epochs.

    Returns the unmasked mean over valid minutes, the mean over valid wear minutes,
    wear coverage (valid wear minutes / 5), the epoch mask (coverage >= 0.2) and
    whether the epoch has any valid minute. Missing minutes are not filled with zero.
    """
    shape=values.shape[:-1]+(values.shape[-1]//5,5)
    val=np.asarray(values,dtype=np.float64).reshape(shape)
    good=np.asarray(valid,dtype=bool).reshape(shape)&np.isfinite(val)&(val>=0)
    worn=np.asarray(wear,dtype=bool).reshape(shape)&good
    n=good.sum(axis=-1);nw=worn.sum(axis=-1)
    raw=np.divide(np.where(good,val,0).sum(axis=-1),n,out=np.full(n.shape,np.nan),where=n>0)
    avg=np.divide(np.where(worn,val,0).sum(axis=-1),nw,out=np.full(nw.shape,np.nan),where=nw>0)
    cov=nw/5
    mask=cov>=.2
    avg[~mask]=np.nan
    return raw,avg,cov,mask,n>0

def monday_weekday(nhanes_weekday):
    return (np.asarray(nhanes_weekday,dtype=int)+5)%7

def tests():
    assert choi_wear(np.zeros(89)).all()
    assert not choi_wear(np.zeros(90)).any()
    assert not choi_wear(np.r_[np.zeros(44),[50,70],np.zeros(44)]).any()
    assert choi_wear(np.r_[np.zeros(43),[50,70,20],np.zeros(44)]).all()
    assert choi_wear(np.r_[np.zeros(44),np.nan,np.zeros(45)]).sum()==89
    z=np.r_[np.ones(1400),np.zeros(90),np.ones(1390)]
    assert not choi_wear(z)[1400:1490].any()
    assert choi_wear(np.r_[np.zeros(45),200,np.zeros(45)],100).all()
    assert not choi_wear(np.r_[np.zeros(45),200,np.zeros(45)]).any()
    a=np.array([[0,10,20,np.nan,999],[0,0,0,0,0]],float)
    raw,avg,cov,mask,obs=epochs(a,np.isfinite(a),np.array([[1,1,0,0,0],[0,0,0,0,0]],bool))
    assert avg[0,0]==5 and cov[0,0]==.4 and raw[0,0]==257.25
    assert np.isnan(avg[1,0]) and not mask[1,0] and raw[1,0]==0
    assert monday_weekday(np.arange(1,8)).tolist()==[6,0,1,2,3,4,5]
    a=np.array([[10,np.nan,np.nan,np.nan,np.nan,20,20,20,20,20]])
    r,x,*_=epochs(a,np.isfinite(a),np.isfinite(a));assert np.nanmean(x)==15
    return 'All 12 boundary, missingness, timestamp and aggregation tests passed.'


def metadata():
    frames=[]
    for year,s in [(2011,'G'),(2013,'H')]:
        d=pd.read_sas(LOCAL/f'DEMO_{s}.XPT',format='xport')
        h=pd.read_sas(LOCAL/f'PAXHD_{s}.XPT',format='xport',encoding='ascii')
        assert d.SEQN.is_unique and h.SEQN.is_unique
        h=h[h.PAXSTS==1].copy()
        z=h.merge(d[['SEQN','RIDAGEYR','RIAGENDR','WTMEC2YR','SDMVSTRA','SDMVPSU']],on='SEQN',how='left',validate='one_to_one',indicator=True)
        assert z['_merge'].eq('both').all() and z.RIDAGEYR.notna().all()
        z=z.drop(columns='_merge');z['cycle']=f'{year}-{year+1}'
        frames.append(z)
    m=pd.concat(frames,ignore_index=True).sort_values('SEQN').reset_index(drop=True)
    m['SEQN']=m.SEQN.astype(int);m['RIDAGEYR']=m.RIDAGEYR.astype(int)
    assert m.SEQN.is_unique
    m['array_row']=np.arange(len(m))
    m['age_group']=pd.cut(m.RIDAGEYR,[6,12,18,30,45,65,np.inf],right=False,labels=['6-11','12-17','18-29','30-44','45-64','65+'])
    m['WTMEC4YR']=m.WTMEC2YR/2
    m.to_csv(DER/'participant_metadata.csv',index=False)
    return m

def ibm(raw,offset):
    """Decode 8-byte IBM floats from the XPT records; SAS missing values become NaN."""
    b=np.ascontiguousarray(raw[:,offset:offset+8]).view('>u8').ravel()
    mant=(b & np.uint64(0x00FFFFFFFFFFFFFF))
    exponent=((b>>np.uint64(56)) & np.uint64(0x7f)).astype(np.int32)
    out=np.ldexp(mant.astype(np.float64),4*(exponent-64)-56)
    out[(b>>np.uint64(63))!=0]*=-1
    first=(b>>np.uint64(56)).astype(np.uint8)
    missing=(mant==0)&((first==ord('.'))|(first==ord('_'))|((first>=65)&(first<=90)))
    out[missing]=np.nan
    return out

def create_array(name,dtype,shape,fill):
    a=np.lib.format.open_memmap(DER/f'{name}.npy',mode='w+',dtype=dtype,shape=shape)
    a[:]=fill
    return a

def cdc(m):
    if (DER/'cdc_complete.json').exists(): return
    n=len(m);shape=(n,9,1440)
    x=create_array('cdc_mims','float64',shape,np.nan)
    pred=create_array('cdc_prediction','int8',shape,0)
    qc=create_array('cdc_qc_valid','bool',shape,False)
    seconds=create_array('cdc_seconds','uint8',shape,0)
    seen=create_array('cdc_observed','bool',shape,False)
    lookup=np.full(int(m.SEQN.max())+1,-1,dtype=np.int32);lookup[m.SEQN]=m.array_row
    startsecs=m.PAXFTIME.map(lambda t:sum(int(v)*k for v,k in zip(str(t).split(':'),[3600,60,1]))).to_numpy()
    firstday=m.PAXFDAY.astype(int).to_numpy()
    audit=[]
    for s in ['G','H']:
        path=DATA/f'PAXMIN_{s}.xpt'
        with pd.read_sas(path,format='xport',iterator=True) as reader:
            start,length,nobs=reader.record_start,reader.record_length,reader.nobs
            fields={f['name'].decode():f['npos'] for f in reader.fields}
            ref=reader.read(10000)
        assert length==({'G':104,'H':106}[s])  # record length differs between cycles
        assert fields=={'SEQN':0,'PAXDAYM':8,'PAXDAYWM':9,'PAXSSNMP':10,'PAXTSM':18,'PAXAISMM':26,'PAXMTSM':34,'PAXMXM':42,'PAXMYM':50,'PAXMZM':58,'PAXPREDM':66,'PAXTRANM':67,'PAXLXMM':68,'PAXLXSDM':76,'PAXQFM':84,'PAXFLGSM':92}
        mm=np.memmap(path,mode='r',dtype='uint8',offset=start,shape=(nobs,length))
        for name in ['SEQN','PAXSSNMP','PAXTSM','PAXMTSM','PAXQFM']:
            np.testing.assert_allclose(ibm(mm[:len(ref)],fields[name]),ref[name],atol=1e-12,rtol=1e-12,equal_nan=True)
        counts=dict(rows=int(nobs),negative_mims=0,qc_flagged=0,partial_minutes=0,cycle=s)
        lastkey=-1
        for pos in range(0,nobs,1000000):
            a=mm[pos:pos+1000000]
            ids=ibm(a,0).astype(int);ix=lookup[ids];assert (ix>=0).all()
            day=a[:,8].astype(int)-ord('0');wd=a[:,9].astype(int)-ord('0')
            sample=ibm(a,10);ts=ibm(a,18)
            elapsed=startsecs[ix]+sample/80
            assert np.all((elapsed//86400).astype(int)+1==day),'PAXDAYM timestamp disagreement'
            minute=((elapsed%86400)//60).astype(int)
            assert np.all((firstday[ix]+day-2)%7+1==wd),'weekday disagreement'
            key=(ix*9+day-1)*1440+minute
            assert key[0]>lastkey and np.all(np.diff(key)>0),'duplicate/out-of-order minute key'
            lastkey=key[-1]
            val=ibm(a,34);quality=ibm(a,84)
            assert np.all(np.isfinite(ts)&(ts>=0)&(ts<=60))
            assert np.all((quality==0)==np.all(a[:,92:length]==ord(' '),axis=1)),'QC flag/string mismatch'
            x.reshape(-1)[key]=val
            pred.reshape(-1)[key]=a[:,66].astype(int)-ord('0')
            qc.reshape(-1)[key]=quality==0
            seconds.reshape(-1)[key]=ts.astype(np.uint8)
            seen.reshape(-1)[key]=True
            counts['negative_mims']+=int(np.sum(val<0));counts['qc_flagged']+=int(np.sum(quality>0));counts['partial_minutes']+=int(np.sum(ts<60))
            if pos%10000000==0:print('CDC',s,pos,'/',nobs,flush=True)
        del mm
        audit.append(counts)
    for a in [x,pred,qc,seconds,seen]:a.flush()
    assert np.isin(np.unique(pred),[0,1,2,3,4]).all()
    assert int(seen.sum())==sum(r['rows'] for r in audit)
    (DER/'cdc_complete.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')

GROUPS=['6-11','12-17','18-29','30-44','45-64','65+']
COLORS=['#0072B2','#56B4E9','#009E73','#E69F00','#D55E00','#CC79A7']
OUT=NPZ_DIR/'qc';OUT.mkdir(parents=True,exist_ok=True)

def ensure_sources(mode):
    """Download the public NHANES files that are not already in data/raw/nhanes1114/."""
    jobs=[]
    for y,s in [(2011,'G'),(2013,'H')]:
        for stem in ['DEMO','PAXHD']:
            jobs.append((f'https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{y}/DataFiles/{stem}_{s}.xpt',DATA/f'{stem}_{s}.XPT',None))
        if mode=='cdc':jobs.append((f'https://ftp.cdc.gov/pub/NHANES/LargeDataFiles/PAXMIN_{s}.xpt',DATA/f'PAXMIN_{s}.xpt',{'G':8125196000,'H':9351691760}[s]))
    if mode=='physionet':
        for v,n in [('AC',375783032),('PAXFLGSM',866692)]:
            jobs.append((f'https://physionet.org/files/minute-level-step-count-nhanes/1.0.2/csv/nhanes_1440_{v}.csv.xz',DATA/f'nhanes_1440_{v}.csv.xz',n))
    for url,path,size in jobs:
        if path.exists():
            if size is not None:assert path.stat().st_size==size, f'Incomplete source: {path}'
            continue
        temp=path.with_suffix(path.suffix+'.partial')
        for attempt in range(8):
            try:
                offset=temp.stat().st_size if temp.exists() else 0
                r=requests.get(url,headers={'Range':f'bytes={offset}-'} if offset else {},stream=True,timeout=(30,90));r.raise_for_status()
                append=offset>0 and r.status_code==206
                with temp.open('ab' if append else 'wb') as f:
                    for block in r.iter_content(256*1024):f.write(block)
                if size:assert temp.stat().st_size==size
                temp.replace(path);break
            except Exception:
                if attempt==7:raise
                time.sleep(5)
        print('Downloaded',path.name,flush=True)
    if mode=='physionet':
        expected={'AC':'bfa0c06babd8b85d649d55611870b809f5b8a039645065ecdba0ac58293fd887','PAXFLGSM':'22591d6ede840d58667ab0fff42e3fb4654fba5be5828ee7c2282312f60bc247'}
        for v,digest in expected.items():
            h=hashlib.sha256()
            with (DATA/f'nhanes_1440_{v}.csv.xz').open('rb') as f:
                while b:=f.read(8*1024*1024):h.update(b)
            assert h.hexdigest()==digest,f'Published PhysioNet SHA256 failed: {v}'

def read_physionet_flags(meta):
    target=DER/'physionet_qc_flags.npy'
    if (DER/'physionet_flags_complete.json').exists():return np.load(target,mmap_mode='r')
    a=create_array('physionet_qc_flags','int8',(len(meta),9,1440),-1)
    lookup=np.full(int(meta.SEQN.max())+1,-1,dtype=int);lookup[meta.SEQN]=meta.array_row
    cols=[f'min_{k:04d}' for k in range(1,1441)];keys=[]
    for d in pd.read_csv(DATA/'nhanes_1440_PAXFLGSM.csv.xz',chunksize=512):
        ix=lookup[d.SEQN.to_numpy(dtype=int)];day=d.PAXDAYM.to_numpy(dtype=int)
        assert (ix>=0).all()
        wd=(meta.PAXFDAY.to_numpy(dtype=int)[ix]+day-2)%7+1
        assert np.array_equal(wd,d.PAXDAYWM.to_numpy(dtype=int))
        v=d[cols].to_numpy();missing=pd.isna(v)
        v=np.where(missing,False,v)
        assert np.isin(v,[True,False]).all()
        a[ix,day-1,:]=np.where(missing,-1,v.astype(np.int8))
        keys.extend((ix*9+day-1).tolist())
    assert len(keys)==len(set(keys))
    a.flush();(DER/'physionet_flags_complete.json').write_text(json.dumps({'subject_days':len(keys)}))
    return a

def figure13(table,mode):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':12,'svg.fonttype':'none'})
    unit='MIMS units/min' if mode=='cdc' else 'activity counts/min'
    title='CDC NHANES 2011-2014: MIMS' if mode=='cdc' else 'PhysioNet NHANES 2011-2014: Activity Counts + Choi'
    fig,axes=plt.subplots(3,1,figsize=(12.5,12))
    fields=['mean_before_mask','mean_after_mask','retained_epoch_percent']
    captions=['(a) Weekly hourly mean activity intensity before the wear-coverage mask',
              '(b) Weekly hourly mean activity intensity after the wear-coverage mask',
              '(c) Weekly hourly wear coverage: percentage of retained 5-minute epochs']
    ticks=np.arange(0,168,12)
    labels=[f'{["Mon","Tue","Wed","Thu","Fri","Sat","Sun"][t//24]} {t%24:02d}:00' for t in ticks]
    for ax,field,caption in zip(axes,fields,captions):
        for age,color in zip(GROUPS,COLORS):
            a=table[table.age_group==age].sort_values('week_hour')
            ax.plot(a.week_hour,a[field],label=age,color=color,lw=1.8)
        ax.legend(title='AgeGroup',loc='lower left' if field==fields[2] else 'upper left',ncol=3,frameon=False,fontsize=9,title_fontsize=9)
        ax.set_xticks(ticks,labels,rotation=45,ha='right');ax.set_xlim(0,167)
        ax.set_xlabel('Time of Week');ax.set_ylabel('Wearing Coverage (%)' if field==fields[2] else f'Mean Intensity\n({unit})')
        ax.grid(True,ls='--',color='#e5e5e5');ax.set_axisbelow(True)
        for sp in ax.spines.values():sp.set_color('#cccccc')
        ax.set_ylim(0,102 if field==fields[2] else float(table[field].max())*1.35)
        ax.set_title(caption,loc='left',fontsize=10,pad=10)
    fig.suptitle(title,fontsize=14,y=.99)
    fig.tight_layout(rect=[0,.023,1,.97],h_pad=2.3)
    fig.text(.5,.008,'Monitor days 2-8 | Clock-aligned 5-minute epochs -> 168 weekly hourly bins | Unweighted descriptive means',ha='center',fontsize=9,color='#555555')
    for ext in ['png','svg']:fig.savefig(OUT/f'{mode}_page13.{ext}',dpi=220)
    plt.close(fig)

def run_page13(mode):
    print(tests(),flush=True)
    ensure_sources(mode);meta=metadata()
    if mode=='cdc':
        cdc(meta)
        values=np.load(DER/'cdc_mims.npy',mmap_mode='r')
        quality=np.load(DER/'cdc_qc_valid.npy',mmap_mode='r')
        prediction=np.load(DER/'cdc_prediction.npy',mmap_mode='r')
    else:
        physionet(meta)
        values=np.load(DER/'physionet_ac.npy',mmap_mode='r')
        quality=read_physionet_flags(meta)
    selected=meta[meta.RIDAGEYR>=6].copy()
    stats={k:np.zeros((6,168),float) for k in ['before_sum','before_n','after_sum','after_n','possible','minute_coverage_sum','participant_before_n','participant_after_n']}
    records=[];xs=[];ms=[];cs=[];sids=[];ages=[];weekdays=[]
    for j,(_,row) in enumerate(selected.iterrows()):
        i=int(row.array_row);g=GROUPS.index(row.age_group)
        v=np.asarray(values[i]);q=np.asarray(quality[i])
        valid=np.isfinite(v)&(v>=0)&(q if mode=='cdc' else q==0)
        if mode=='cdc':wear=np.isin(prediction[i],[1,2])
        else:wear=choi_wear(np.where(valid,v,np.nan).ravel()).reshape(9,1440)
        raw,masked,cov,mask,observed=epochs(v[1:8],valid[1:8],wear[1:8])
        included=bool(observed.any())
        records.append(dict(SEQN=int(row.SEQN),RIDAGEYR=int(row.RIDAGEYR),age_group=row.age_group,cycle=row.cycle,
                            included=included,valid_minutes=int(valid[1:8].sum()),wear_minutes=int((valid&wear)[1:8].sum()),
                            observed_epochs=int(observed.sum()),retained_epochs=int(mask.sum()),
                            full_week_retained_epoch_fraction=float(mask.mean())))
        if not included:continue
        wd=(int(row.PAXFDAY)+np.arange(2,9)-2)%7+1
        week=monday_weekday(wd)
        assert sorted(week.tolist())==list(range(7))
        h=(week[:,None]*24+np.arange(24)).ravel()
        a=raw.reshape(7,24,12);b=masked.reshape(7,24,12)
        na=np.isfinite(a).sum(axis=2).ravel();nb=np.isfinite(b).sum(axis=2).ravel()
        updates={'before_sum':np.nansum(a,axis=2).ravel(),'before_n':na,'after_sum':np.nansum(b,axis=2).ravel(),'after_n':nb,
                 'possible':np.full(168,12),'minute_coverage_sum':cov.reshape(7,24,12).sum(axis=2).ravel(),
                 'participant_before_n':(na>0).astype(int),'participant_after_n':(nb>0).astype(int)}
        for k,z in updates.items():stats[k][g,h]+=z
        xs.append(masked);ms.append(mask);cs.append(cov);sids.append(int(row.SEQN));ages.append(int(row.RIDAGEYR));weekdays.append(wd)
        if j%2000==0:print(mode,'subjects',j,'/',len(selected),flush=True)
    people=pd.DataFrame(records);people.to_csv(OUT/f'{mode}_participant_qc.csv',index=False)
    counts=people.groupby('age_group',observed=True,sort=False).agg(pam_participants=('SEQN','size'),included=('included','sum'),
            any_retained_epoch=('retained_epochs',lambda x:int((x>0).sum())),valid_minutes=('valid_minutes','sum'),wear_minutes=('wear_minutes','sum')).reindex(GROUPS)
    counts.to_csv(OUT/f'{mode}_cohort_counts.csv')
    rows=[]
    for g,age in enumerate(GROUPS):
        for h in range(168):
            z={k:v[g,h] for k,v in stats.items()};ratio=lambda a,b:z[a]/z[b] if z[b] else np.nan
            rows.append(dict(age_group=age,week_hour=h,weekday=['Mon','Tue','Wed','Thu','Fri','Sat','Sun'][h//24],hour=h%24,
                             mean_before_mask=ratio('before_sum','before_n'),mean_after_mask=ratio('after_sum','after_n'),
                             retained_epoch_percent=100*ratio('after_n','possible'),minute_wear_percent=100*ratio('minute_coverage_sum','possible'),
                             observed_epochs=int(z['before_n']),retained_epochs=int(z['after_n']),possible_epochs=int(z['possible']),
                             participants_before=int(z['participant_before_n']),participants_after=int(z['participant_after_n'])))
    table=pd.DataFrame(rows);assert len(table)==1008 and table.retained_epochs.gt(0).all()
    assert table.retained_epochs.le(table.observed_epochs).all()
    table.to_csv(OUT/f'{mode}_page13_hourly.csv',index=False)
    figure13(table,mode)
    np.savez_compressed(NPZ_DIR/f'{mode}_page13_inputs.npz',SEQN=np.array(sids),RIDAGEYR=np.array(ages),
                        x=np.asarray(xs),m=np.asarray(ms),wear_fraction=np.asarray(cs,dtype=np.float32),
                        PAXDAYWM=np.array(weekdays,dtype=np.int8),hour=np.arange(288)//12,
                        monitor_day=np.arange(2,9),minute_of_day=np.arange(288)*5)
    report={'version':mode,'participants':len(sids),'chronological_age_groups':GROUPS,'panels':3,'weekly_bins_per_group':168,
            'unique_SEQN':len(sids)==len(set(sids)),'missing_age':int(people.RIDAGEYR.isna().sum()),'all_hour_bins_nonempty':True,
            'epoch_minutes':5,'epoch_coverage_threshold':.2,'unweighted':True,'smoothing':False,
            'wear':'CDC PAXPREDM in {1,2}; unknown/nonwear excluded' if mode=='cdc' else 'locally calculated actigraph.sleepr-style Choi 90/30/2 on AC; invalid minutes break bouts',
            'validity':'finite nonnegative intensity and no minute QC flags; true zero intensity retained',
            'time_order':'weekdays for plotting; monitor days 2-8 for saved input array; all 9 recording days used for Choi detection',
            'cohort_rule':'age>=6 and at least one valid observed epoch on monitor days 2-8; same cohort before/after mask',
            'not_original_model_cohort':'No mortality eligibility or model-window selection applied to these descriptive input plots.',
            'counts':counts.reset_index().to_dict('records')}
    (OUT/f'{mode}_validation.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(report,indent=2,ensure_ascii=False),flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plot-only',action='store_true',help='Redraw the figure from qc/cdc_page13_hourly.csv without reading raw data.')
    args=parser.parse_args()
    if args.plot_only:
        table=pd.read_csv(OUT/'cdc_page13_hourly.csv')
        figure13(table,'cdc')
        print('Redrawn from saved hourly data: qc/cdc_page13.png and .svg')
    else:
        run_page13('cdc')
