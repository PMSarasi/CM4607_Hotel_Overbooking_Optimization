"""Stage 08D.1: diagnostic-only reliability analysis of frozen predictions."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import (brier_score_loss, log_loss, roc_auc_score,
    average_precision_score, confusion_matrix, roc_curve, precision_recall_curve)

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / 'results/tables'
FIGURES = ROOT / 'results/figures'
CONFIG = ROOT / 'models/calibration/selected_calibration_config.json'
METHODS = ['historical_prior', 'raw', 'sigmoid']
SEED, REPS = 42, 5000
CHECKS = []

def check(name, condition):
    CHECKS.append({'check': name, 'status': 'PASS' if condition else 'FAIL'})
    print(f"[{CHECKS[-1]['status']}] {name}")
    if not condition:
        raise ValueError(name)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def save(name, rows):
    pd.DataFrame(rows).to_csv(TABLES / f'cal_robust_{name}.csv', index=False)

def figure(name):
    plt.tight_layout()
    plt.savefig(FIGURES / f'cal_robust_{name}.png', dpi=180)
    plt.close()

def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    tn, fp, fn, tp = confusion_matrix(y, p >= .5, labels=[0,1]).ravel()
    # Undefined ratios remain NaN in metric/subgroup exports.
    # Replay and threshold diagnostics use the original zero-division convention.
    div = lambda a,b: a/b if b else np.nan
    return dict(records=len(y), cancelled=int(y.sum()), observed_rate=y.mean(),
        mean_probability=p.mean(), bias=p.mean()-y.mean(),
        brier_score=brier_score_loss(y,p), log_loss=log_loss(y,p,labels=[0,1]),
        roc_auc=roc_auc_score(y,p) if len(np.unique(y))==2 else np.nan,
        average_precision=average_precision_score(y,p) if len(np.unique(y))==2 else np.nan,
        accuracy=(tp+tn)/len(y), precision=div(tp,tp+fp), recall=div(tp,tp+fn),
        f1_score=div(2*tp,2*tp+fp+fn), specificity=div(tn,tn+fp))

def wilson(k,n):
    z=1.95996398454; p=k/n; d=1+z*z/n
    c=(p+z*z/(2*n))/d; h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return max(0,c-h),min(1,c+h)

def reliability(g, method, scheme):
    p=g.p_cancel
    if scheme=='equal_width':
        bins=pd.cut(p,np.linspace(0,1,11),include_lowest=True)
    elif p.nunique()==1:
        bins=pd.Series('constant',index=g.index)
    else:
        bins=pd.qcut(p,10,duplicates='drop')
    rows=[]
    for b,h in g.groupby(bins,observed=True):
        n=len(h); k=int(h.actual_cancelled.sum()); lo,hi=wilson(k,n)
        rows.append(dict(method=method,scheme=scheme,bin=str(b),records=n,
            cancelled=k,mean_probability=h.p_cancel.mean(),observed_rate=k/n,
            lower95=lo,upper95=hi,sparse=n<50))
    check(f'{method} {scheme} bin coverage',sum(r['records'] for r in rows)==len(g))
    return rows

def bootstrap(wide):
    rng=np.random.default_rng(SEED)
    y=wide.actual_cancelled.to_numpy()
    losses={m:(wide[m].to_numpy()-y)**2 for m in METHODS}
    rows=[]
    for a,b in [('sigmoid','raw'),('sigmoid','historical_prior'),('raw','historical_prior')]:
        delta=losses[a]-losses[b]
        # Non-overlapping calendar blocks; preserve all reservations in sampled blocks.
        for scheme,days in [('reservation',0),('calendar_7_day',7),('calendar_14_day',14)]:
            if days:
                dates=pd.to_datetime(wide.estimated_booking_date)
                block=((dates-dates.min()).dt.days//days).to_numpy()
                sums=np.bincount(block,weights=delta); counts=np.bincount(block)
                keep=counts>0; sums,counts=sums[keep],counts[keep]
            else:
                sums=delta; counts=np.ones(len(delta))
            n=len(sums); draws=[]
            for start in range(0,REPS,100):
                ix=rng.integers(0,n,size=(min(100,REPS-start),n))
                draws.extend(sums[ix].sum(axis=1)/counts[ix].sum(axis=1))
            lo,hi=np.quantile(draws,[.025,.975])
            rows.append(dict(comparison=f'{a} minus {b}',scheme=scheme,units=n,
                repetitions=REPS,seed=SEED,difference=delta.mean(),lower95=lo,upper95=hi,
                includes_zero=bool(lo<=0<=hi)))
    return pd.DataFrame(rows)

def main():
    TABLES.mkdir(parents=True,exist_ok=True); FIGURES.mkdir(parents=True,exist_ok=True)
    names=['cal_test_predictions.csv','cal_test_metrics.csv','cal_method_predictions.csv',
           'cal_test_evaluation_summary.json','cal_test_input_integrity.csv']
    protected=[TABLES/n for n in names]+[CONFIG]
    before={p:digest(p) for p in protected}
    cfg=json.loads(CONFIG.read_text(encoding='utf-8'))
    summary=json.loads((TABLES/names[3]).read_text(encoding='utf-8'))
    check('Frozen sigmoid selection',cfg['selected_method']==summary['selected_method']=='sigmoid')
    check('No test-driven selection reported',not summary['test_performance_used_for_selection'])
    check('Frozen configuration hash',before[CONFIG]==summary['selection_config_sha256'])
    # Verify the actual serialized artifacts without loading or fitting them.
    model=ROOT/'models/temporal_robustness'/f"{cfg['base_model_candidate']}.joblib"
    calibrator=ROOT/cfg['calibrator_path'].replace('\\','/')
    for path,key in [(model,'base_model_sha256'),(calibrator,'calibrator_sha256')]:
        before[path]=digest(path)
        check(f'{path.name} frozen hash',before[path]==cfg[key]==summary[key])
    d=pd.read_csv(TABLES/names[0]); saved=pd.read_csv(TABLES/names[1]); dev=pd.read_csv(TABLES/names[2])
    check('Expected methods',set(d.method)==set(METHODS))
    check('Test only',set(d.partition)=={'test'})
    check('Unique reservation-method pairs',not d.duplicated(['record_id','method']).any())
    check('Binary labels',d.actual_cancelled.isin([0,1]).all())
    check('Finite bounded probabilities',np.isfinite(d[['p_cancel','p_show','p_cancel_raw']]).all().all() and d[['p_cancel','p_show','p_cancel_raw']].apply(lambda s:s.between(0,1).all()).all())
    check('Complementary probabilities',np.allclose(d.p_cancel+d.p_show,1,atol=1e-12,rtol=0))
    check('Identical reservation sets',all(set(d[d.method==m].record_id)==set(d.record_id) for m in METHODS))
    cols=['actual_cancelled','estimated_booking_date','arrival_date','reserved_room_type','lead_time','total_nights','p_cancel_raw']
    check('Consistent reservation attributes',d.groupby('record_id')[cols].nunique(dropna=False).eq(1).all().all())
    check('Development/test disjoint',not set(d.record_id)&set(dev.record_id))
    check('No missing diagnostic inputs',not d[cols].isna().any().any())
    check('Fixed threshold predictions',np.array_equal(d.predicted_cancelled,(d.p_cancel>=.5).astype(int)))
    wide=d.pivot(index='record_id',columns='method',values='p_cancel').join(d[d.method=='raw'].set_index('record_id')[cols])
    check('Expected test population',len(wide)==summary['test_records']==4564 and wide.actual_cancelled.sum()==1255)
    check('Raw score identity',np.allclose(wide.raw,wide.p_cancel_raw,atol=1e-12,rtol=0))
    check('Historical prior identity',np.allclose(wide.historical_prior,cfg['historical_prior'],atol=1e-12,rtol=0))
    rows=[]; rel=[]; thresholds=[]
    for m in METHODS:
        g=d[d.method==m]; y=g.actual_cancelled; p=g.p_cancel
        r=metrics(y,p); old=saved[saved.method==m].iloc[0]
        for key in ['brier_score','log_loss','roc_auc','average_precision','accuracy','recall','f1_score','precision']:
            value=r[key]; value=0 if np.isnan(value) else value
            check(f'{m} {key} replay',np.isclose(value,old[key],atol=1e-10,rtol=0))
        rows.append(dict(method=m,**r))
        for scheme in ['equal_width','equal_frequency']:
            rel.extend(reliability(g,m,scheme))
        for t in np.arange(.10,.601,.05):
            tn,fp,fn,tp=confusion_matrix(y,p>=round(t,2),labels=[0,1]).ravel()
            pr=tp/(tp+fp) if tp+fp else 0; re=tp/(tp+fn)
            thresholds.append(dict(method=m,threshold=round(t,2),tn=tn,fp=fp,fn=fn,tp=tp,
                precision=pr,recall=re,f1=2*pr*re/(pr+re) if pr+re else 0,
                balanced_accuracy=(re+tn/(tn+fp))/2))
    save('metric_replay',rows); save('reliability',rel); save('thresholds',thresholds)
    boot=bootstrap(wide); save('bootstrap',boot)
    d['booking_month']=pd.to_datetime(d.estimated_booking_date).dt.to_period('M').astype(str)
    d['lead_group']=pd.cut(d.lead_time,[-1,7,30,60],labels=['0-7','8-30','31-60'])
    d['stay_group']=pd.cut(d.total_nights,[0,1,3,7,14],labels=['1','2-3','4-7','8-14'])
    groups=[]
    for col in ['booking_month','reserved_room_type','lead_group','stay_group']:
        check(f'{col} coverage',d[col].notna().all())
        for (m,b),g in d.groupby(['method',col],observed=True):
            r=metrics(g.actual_cancelled,g.p_cancel); lo,hi=wilson(r['cancelled'],len(g))
            groups.append(dict(method=m,group_type=col,group=str(b),**r,observed_lower95=lo,observed_upper95=hi,sparse=len(g)<50))
    save('subgroups',groups)
    fit=dev[(dev.partition==cfg['calibrator_fitting_partition']) & (dev.method=='raw')]
    check('Fitting population count',len(fit)==cfg['fitting_records'] and fit.record_id.is_unique)
    lo,hi=fit.p_cancel_raw.min(),fit.p_cancel_raw.max()
    ranges=[]
    for name,g in [('validation',fit),('calibration',dev[(dev.partition=='calibration')&(dev.method=='raw')]),('test',d[d.method=='raw'])]:
        p=g.p_cancel_raw; ranges.append(dict(partition=name,records=len(p),fitting_min=lo,fitting_max=hi,
            score_min=p.min(),score_max=p.max(),below=int((p<lo).sum()),above=int((p>hi).sum()),outside_fraction=((p<lo)|(p>hi)).mean()))
    save('score_range',ranges)
    for scheme in ['equal_width','equal_frequency']:
        plt.figure(figsize=(8,6)); plt.plot([0,1],[0,1],'k--',label='Perfect calibration')
        for m in METHODS:
            g=pd.DataFrame(rel); g=g[(g.method==m)&(g.scheme==scheme)]
            plt.errorbar(g.mean_probability,g.observed_rate,yerr=[g.observed_rate-g.lower95,g.upper95-g.observed_rate],fmt='o-',capsize=3,label=m)
        plt.xlabel('Mean predicted cancellation probability'); plt.ylabel('Observed cancellation rate'); plt.title(f'Reliability: {scheme} (Wilson 95% intervals)'); plt.legend(); figure(scheme)
    # Constant scores have no ranking skill. Use the prevalence reference
    # for PR, rather than connecting the two constant-score endpoints.
    y = wide.actual_cancelled
    prevalence = float(y.mean())
    for kind in ['roc', 'precision_recall']:
        plt.figure(figsize=(8, 6))
        if kind == 'roc':
            plt.plot([0, 1], [0, 1], color='gray', linestyle=':',
                     label='Historical prior (AUC = 0.5000)')
        else:
            plt.axhline(prevalence, color='gray', linestyle=':',
                        label=f'No-skill / historical prior (AP = {prevalence:.4f})')
        for m, color, style, width in [
            ('raw', 'tab:orange', '-', 2.8),
            ('sigmoid', 'tab:green', '--', 1.5),
        ]:
            p = wide[m]
            if kind == 'roc':
                x, z, _ = roc_curve(y, p)
                label = f'{m} (AUC = {roc_auc_score(y, p):.4f})'
            else:
                z, x, _ = precision_recall_curve(y, p)
                label = f'{m} (AP = {average_precision_score(y, p):.4f})'
            plt.plot(x, z, color=color, linestyle=style, linewidth=width, label=label)
        plt.xlabel('False positive rate' if kind == 'roc' else 'Recall')
        plt.ylabel('True positive rate' if kind == 'roc' else 'Precision')
        plt.title('Reserved test ROC' if kind == 'roc' else 'Reserved test precision-recall')
        plt.legend()
        figure(kind)
    plt.figure(figsize=(8,5)); t=pd.DataFrame(thresholds); t=t[t.method=='sigmoid']
    for key in ['precision','recall','f1','balanced_accuracy']: plt.plot(t.threshold,t[key],marker='o',label=key)
    plt.axvline(.5,linestyle='--',color='black'); plt.xlabel('Diagnostic threshold'); plt.ylabel('Metric'); plt.legend(); figure('thresholds')
    plt.figure(figsize=(9, 5))
    g = pd.DataFrame(groups)
    g = g[(g.method == 'sigmoid') & (g.group_type == 'booking_month')].sort_values('group')
    x = np.arange(len(g))
    plt.plot(x, g.observed_rate, 'o-', label='Observed')
    plt.plot(x, g.mean_probability, 'o-', label='Predicted')
    plt.xticks(x, [f'{month}\n(n={n:,})' for month, n in zip(g.group, g.records)])
    plt.ylabel('Cancellation rate')
    plt.legend()
    plt.title('Booking month (July is partial)')
    figure('monthly')
    plt.figure(figsize=(9,6)); x=np.arange(len(boot)); plt.errorbar(boot.difference,x,xerr=[boot.difference-boot.lower95,boot.upper95-boot.difference],fmt='o',capsize=3); plt.axvline(0,color='black',linestyle='--'); plt.yticks(x,boot.comparison+' / '+boot.scheme,fontsize=8); plt.xlabel('Paired Brier difference (95% percentile interval)'); figure('bootstrap')
    integrity=[]
    for p,h in before.items():
        after=digest(p); integrity.append(dict(file=p.relative_to(ROOT).as_posix(),sha256_before=h,sha256_after=after,unchanged=h==after)); check(f'Unchanged: {p.name}',h==after)
    save('input_integrity',integrity)
    (TABLES/'cal_robust_summary.json').write_text(json.dumps(dict(stage='08D.1',selected_method='sigmoid',records=len(wide),bootstrap_repetitions=REPS,seed=SEED,model_refitted=False,calibrator_refitted=False,test_used_for_selection=False,limitations=['Diagnostic analysis only; no threshold selection.','Undefined precision is NaN (blank CSV) in metric and subgroup exports; replay and threshold diagnostics use zero when no positives are predicted.','Raw and sigmoid ranking curves may overlap; the PR reference is observed positive prevalence.','Wilson intervals assume independent observations.','Calendar block bootstrap is a sensitivity analysis; few blocks and residual dependence limit inference.','July is partial; sparse groups are uncertain.','Historical feature snapshots and prior exploratory test exposure remain limitations.']),indent=2),encoding='utf-8')
    print('Stage 08D.1 complete. Frozen method preserved. No optimizer export created.')

if __name__=='__main__':
    try:
        main()
    finally:
        TABLES.mkdir(parents=True,exist_ok=True)
        save('checks',CHECKS)
