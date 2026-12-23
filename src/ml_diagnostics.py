"""Stage 07B: development-only cancellation probability diagnostics."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score, average_precision_score, brier_score_loss,
    log_loss, confusion_matrix, precision_recall_curve)
from sklearn.calibration import calibration_curve
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parents[1]
FE = ROOT / 'data/processed/feature_engineering'
ML = ROOT / 'data/processed/ml_training'
TABLE = ROOT / 'results/tables'
FIG = ROOT / 'results/figures'
TARGET = 'is_canceled'
CATS = ['reserved_room_type','meal','market_segment','distribution_channel','customer_type']

def require(condition, message):
    if not condition:
        raise ValueError(message)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def metrics(y, p, threshold=.5):
    h = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, h, labels=[0,1]).ravel()
    both = len(np.unique(y)) == 2
    return dict(accuracy=accuracy_score(y,h), balanced_accuracy=balanced_accuracy_score(y,h) if both else np.nan,
        precision=precision_score(y,h,zero_division=0), recall=recall_score(y,h,zero_division=0),
        f1_score=f1_score(y,h,zero_division=0), roc_auc=roc_auc_score(y,p) if both else np.nan,
        average_precision=average_precision_score(y,p) if both else np.nan,
        brier_score=brier_score_loss(y,p), log_loss=log_loss(y,p,labels=[0,1]),
        mean_predicted_probability=np.mean(p), observed_cancellation_rate=np.mean(y),
        true_negative=tn,false_positive=fp,false_negative=fn,true_positive=tp)

def main():
    TABLE.mkdir(parents=True,exist_ok=True); FIG.mkdir(parents=True,exist_ok=True)
    paths = {f'{k}_{s}':FE/f'{k}_{s}.csv' for s in ['train','validation'] for k in ['X','y','metadata']}
    paths.update(predictions=ML/'initial_validation_predictions.csv', comparison=TABLE/'ml_initial_model_comparison.csv',
                 config=ML/'initial_ml_configuration.json', integrity=TABLE/'ml_initial_input_integrity.csv')
    before={k:digest(v) for k,v in paths.items()}
    config=json.loads(paths['config'].read_text(encoding='utf-8-sig'))
    require(config['calibration_data_used'] is False and config['test_data_used'] is False,'Unexpected initial data policy')
    original=pd.read_csv(paths['integrity'])
    for r in original.itertuples():
        require(before[r.input_file]==r.sha256_before==r.sha256_after,f'Input hash mismatch: {r.input_file}')
    X={s:pd.read_csv(paths[f'X_{s}']) for s in ['train','validation']}
    y={s:pd.read_csv(paths[f'y_{s}'])[TARGET].to_numpy() for s in X}
    meta={s:pd.read_csv(paths[f'metadata_{s}'],parse_dates=['estimated_booking_date','departure_date','outcome_date']) for s in X}
    for s,n in [('train',12594),('validation',1823)]:
        require(len(X[s])==len(y[s])==len(meta[s])==n,f'Length mismatch {s}')
        require(list(X[s])==config['feature_configurations']['engineered'],f'Feature mismatch {s}')
        require(not X[s].isna().any().any(),f'Missing predictors {s}')
        require(meta[s].record_id.is_unique and np.array_equal(y[s],meta[s][TARGET]),f'Metadata mismatch {s}')
        require(set(y[s])=={0,1},f'Invalid target {s}')
    require(not set(meta['train'].record_id)&set(meta['validation'].record_id),'Overlapping IDs')
    require(meta['train'].outcome_date.max()<meta['validation'].estimated_booking_date.min(),'Outcome chronology violation')
    pred=pd.read_csv(paths['predictions']); comp=pd.read_csv(paths['comparison'])
    require(pred.record_id.is_unique and set(pred.record_id)==set(meta['validation'].record_id),'Prediction ID mismatch')
    pred=pred.set_index('record_id').loc[meta['validation'].record_id].reset_index()
    actual=y['validation']; require(np.array_equal(pred.actual_is_canceled,actual),'Prediction label mismatch')
    ids=comp.experiment_id.tolist(); require(len(ids)==len(set(ids))==14 and set(pred.columns)==set(ids+['record_id','actual_is_canceled']),'Experiment mismatch')
    outputs={}; rows=[]; thresholds=[]; reliability=[]; distributions=[]; groups=[]
    best=comp.sort_values(['validation_brier_score','validation_log_loss','validation_roc_auc'],ascending=[True,True,False]).drop_duplicates('model')
    require(best.iloc[0].experiment_id==config['initial_best_experiment'],'Initial ranking mismatch')
    lead=pd.cut(X['validation'].lead_time,[-1,7,14,30,60],labels=['0-7','8-14','15-30','31-60'])
    subgroup={'room':X['validation'].reserved_room_type,'lead_time':lead,'market_segment':X['validation'].market_segment}
    for r in comp.itertuples():
        p=pred[r.experiment_id].to_numpy(); require(np.isfinite(p).all() and ((p>=0)&(p<=1)).all(),'Invalid probability')
        m=metrics(actual,p)
        for k,v in m.items():
            require(np.isclose(v,getattr(r,'validation_'+k),atol=1e-6,rtol=1e-6),f'Metric mismatch {r.experiment_id}: {k}')
        rows.append(dict(experiment_id=r.experiment_id,**m))
        for t in np.arange(.05,1,.05):
            thresholds.append(dict(experiment_id=r.experiment_id,threshold=round(t,2),**metrics(actual,p,t)))
        bins=pd.cut(p,np.linspace(0,1,11),include_lowest=True)
        for b in bins.categories:
            mask=np.asarray(bins==b)
            if mask.any(): reliability.append(dict(experiment_id=r.experiment_id,bin=str(b),records=mask.sum(),mean_probability=p[mask].mean(),observed_rate=actual[mask].mean()))
        for c in [0,1]:
            z=p[actual==c]; distributions.append(dict(experiment_id=r.experiment_id,actual_class=c,records=len(z),mean=z.mean(),std=z.std(),minimum=z.min(),p25=np.quantile(z,.25),median=np.median(z),p75=np.quantile(z,.75),maximum=z.max()))
        if r.experiment_id in set(best.experiment_id):
            for name,values in subgroup.items():
                for value in values.dropna().unique():
                    mask=np.asarray(values==value); groups.append(dict(experiment_id=r.experiment_id,group=name,value=str(value),records=mask.sum(),cancelled=actual[mask].sum(),small_group=mask.sum()<50,**metrics(actual[mask],p[mask])))
    outputs['metric_recalculation']=pd.DataFrame(rows); outputs['threshold_sensitivity']=pd.DataFrame(thresholds)
    outputs['reliability_bins']=pd.DataFrame(reliability); outputs['probability_distribution']=pd.DataFrame(distributions); outputs['subgroup_performance']=pd.DataFrame(groups)
    outputs['generalization']=comp[['experiment_id','train_roc_auc','validation_roc_auc','roc_auc_generalization_gap','train_brier_score','validation_brier_score','brier_generalization_gap']].copy()
    numeric=[]; categorical=[]; drift=[]
    for f in X['train']:
        a,b=X['train'][f],X['validation'][f]
        if f in CATS:
            levels=sorted(set(a)|set(b)); total_variation=0
            for v in levels:
                ma,mb=np.asarray(a==v),np.asarray(b==v); pa,pb=ma.mean(),mb.mean(); total_variation+=abs(pa-pb)/2
                categorical.append(dict(feature=f,value=v,train_count=ma.sum(),validation_count=mb.sum(),train_share=pa,validation_share=pb,train_cancellation_rate=y['train'][ma].mean() if ma.any() else np.nan,validation_cancellation_rate=actual[mb].mean() if mb.any() else np.nan,unseen_in_training=not ma.any()))
            drift.append(dict(feature=f,total_variation=total_variation,unseen_validation_records=(~b.isin(a)).sum()))
        else:
            sd=np.sqrt((a.var(ddof=0)+b.var(ddof=0))/2)
            numeric.append(dict(feature=f,train_mean=a.mean(),validation_mean=b.mean(),train_std=a.std(),validation_std=b.std(),standardized_mean_difference=(b.mean()-a.mean())/sd if sd else 0,ks_statistic=ks_2samp(a,b).statistic))
    outputs['numeric_drift']=pd.DataFrame(numeric); outputs['categorical_groups']=pd.DataFrame(categorical); outputs['categorical_drift']=pd.DataFrame(drift)
    temporal=[]; leadgroups=[]
    for s in X:
        months=meta[s].estimated_booking_date.dt.to_period('M')
        for month in sorted(months.unique()):
            mask=np.asarray(months==month); temporal.append(dict(partition=s,booking_month=str(month),records=mask.sum(),cancelled=y[s][mask].sum(),cancellation_rate=y[s][mask].mean()))
        cuts=pd.cut(X[s].lead_time,[-1,7,14,30,60],labels=['0-7','8-14','15-30','31-60'])
        for v in cuts.cat.categories:
            mask=np.asarray(cuts==v); leadgroups.append(dict(partition=s,lead_group=v,records=mask.sum(),cancellation_rate=y[s][mask].mean() if mask.any() else np.nan))
    outputs['temporal_rates']=pd.DataFrame(temporal); outputs['lead_time_rates']=pd.DataFrame(leadgroups)
    # Fixed 74-day maturity gap; candidate development folds inside training only.
    folds=[]; dates=meta['train'].estimated_booking_date
    for start in pd.to_datetime(['2015-11-01','2015-12-01','2016-01-01','2016-02-01','2016-03-01']):
        end=start+pd.DateOffset(months=1); tr=np.asarray(dates<start-pd.Timedelta(days=74)); va=np.asarray((dates>=start)&(dates<end))
        require(not tr.any() or meta['train'].loc[tr,'outcome_date'].max()<start,'Fold maturity violation')
        folds.append(dict(validation_start=start.date(),validation_end_exclusive=end.date(),training_records=tr.sum(),validation_records=va.sum(),training_cancelled=y['train'][tr].sum(),validation_cancelled=y['train'][va].sum(),feasible=tr.sum()>=500 and va.sum()>=100 and len(np.unique(y['train'][tr]))==2 and len(np.unique(y['train'][va]))==2))
    outputs['fold_feasibility']=pd.DataFrame(folds)
    fig,ax=plt.subplots(figsize=(10,7))
    for r in best.itertuples():
        if r.model=='dummy_prior': continue
        p=pred[r.experiment_id].to_numpy(); precision,recall,_=precision_recall_curve(actual,p)
        ax.step(recall[::-1],precision[::-1],where='pre',label=f'{r.model} ({r.feature_configuration}, AP={average_precision_score(actual,p):.3f})')
    ax.axhline(actual.mean(),linestyle='--',color='gray',label=f'Prevalence / dummy AP={actual.mean():.3f}')
    ax.set(xlabel='Recall',ylabel='Precision',title='Validation precision-recall curves (best Brier configuration)',xlim=(0,1),ylim=(0,1.03)); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(FIG/'ml_diag_01_precision_recall.png',dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,6)); ax.plot([0,1],[0,1],'--',color='gray')
    for r in best.itertuples():
        obs,avg=calibration_curve(actual,pred[r.experiment_id],n_bins=10,strategy='uniform'); ax.plot(avg,obs,'o-',label=r.model)
    ax.set(xlabel='Mean predicted probability',ylabel='Observed cancellation rate',title='Development validation reliability (uncalibrated)',xlim=(0,1),ylim=(0,1)); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(FIG/'ml_diag_02_reliability.png',dpi=180); plt.close(fig)
    winner=best.iloc[0].experiment_id; p=pred[winner].to_numpy()
    fig,ax=plt.subplots(figsize=(9,6)); ax.hist([p[actual==0],p[actual==1]],bins=np.linspace(0,1,21),density=True,label=['Non-cancelled','Cancelled'],alpha=.65); ax.axvline(.5,linestyle='--',color='black'); ax.set(xlabel='Predicted cancellation probability',ylabel='Density',title=winner); ax.legend(); fig.tight_layout(); fig.savefig(FIG/'ml_diag_03_probability_distribution.png',dpi=180); plt.close(fig)
    t=outputs['threshold_sensitivity'].query('experiment_id == @winner'); fig,ax=plt.subplots(figsize=(9,6))
    for k in ['accuracy','precision','recall','f1_score']: ax.plot(t.threshold,t[k],label=k)
    ax.set(xlabel='Classification threshold',ylabel='Score',title='Development threshold sensitivity'); ax.legend(); fig.tight_layout(); fig.savefig(FIG/'ml_diag_04_threshold_sensitivity.png',dpi=180); plt.close(fig)
    after={k:digest(v) for k,v in paths.items()}; require(before==after,'Input files changed')
    outputs['input_integrity']=pd.DataFrame([dict(input_file=k,sha256_before=v,sha256_after=after[k],unchanged=v==after[k]) for k,v in before.items()])
    for name,df in outputs.items(): df.to_csv(TABLE/f'ml_diag_{name}.csv',index=False)
    print('STAGE 07B - DIAGNOSTICS COMPLETE'); print('All 14 validation metric sets reproduced; inputs unchanged.')
    print('\nBest initial model:',winner); print(t[['threshold','accuracy','precision','recall','f1_score']].to_string(index=False))
    print('\nNUMERIC DRIFT\n',outputs['numeric_drift'].to_string(index=False)); print('\nCATEGORICAL DRIFT\n',outputs['categorical_drift'].to_string(index=False)); print('\nFOLD FEASIBILITY\n',outputs['fold_feasibility'].to_string(index=False))
    print(f'\nSaved {len(outputs)} tables and 4 figures. Calibration and test not loaded.')

if __name__=='__main__':
    main()
