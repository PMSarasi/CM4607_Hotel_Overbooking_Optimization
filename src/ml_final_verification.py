"""Stage 07G: read-only verification of development model artifacts."""
from pathlib import Path
import hashlib
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score, log_loss
from src import ml_temporal_robustness as robust

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / 'results' / 'tables'
MODELS = ROOT / 'models' / 'temporal_robustness'
FE = ROOT / 'data' / 'processed' / 'feature_engineering'
SOURCE = ROOT / 'data' / 'processed' / 'city_hotel_optimization_preparation.csv'
PREFIX = 'ml_final_verification_'
checks = []


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else hashlib.sha256(f.read()).hexdigest()


def check(name, condition, details=''):
    passed = bool(condition)
    checks.append(dict(check=name, status='PASS' if passed else 'FAIL', details=str(details)))
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: {details}")
    if not passed:
        raise AssertionError(name)


def save(rows, name):
    pd.DataFrame(rows).to_csv(TABLES / (PREFIX + name + '.csv'), index=False)


def close(a, b):
    return np.allclose(a, b, rtol=0, atol=1e-10)


def main():
    print('STAGE 07G - FINAL MODEL VERIFICATION')
    config_path = MODELS / 'ml_robust_selection_config.json'
    names = ['cv_fold_metrics', 'cv_predictions', 'validation_metrics', 'validation_predictions', 'training_population', 'model_artifacts']
    paths = {n: TABLES / f'ml_robust_{n}.csv' for n in names}
    config = json.loads(config_path.read_text(encoding='utf-8'))
    data = {n: pd.read_csv(p) for n,p in paths.items()}
    selection = config['selection']
    features = config['features']
    artifacts = data['model_artifacts']
    expected = {s for s in selection['shortlist'] if '__alpha_' in s}
    check('Artifact inventory matches shortlist', set(artifacts.candidate)==expected and artifacts.candidate.is_unique)
    protected = [SOURCE, config_path, *paths.values(), *[FE / f'{kind}_{part}.csv' for kind in ['X','y','metadata'] for part in ['train','validation']], *[ROOT / p for p in artifacts.artifact_path]]
    before = {p: digest(p) for p in protected}
    check('Feature configuration matches Stage 07E', features == robust.FEATURES and len(features)==16)
    # Independently reconstruct features and populations; never select by actual outcome.
    cols = list(dict.fromkeys(['record_id','estimated_booking_date','arrival_date','departure_date','outcome_date','is_canceled', *[f for f in features if f not in ['lead_time_log','arrival_weekday_sin','arrival_weekday_cos']]]))
    parts = []
    for chunk in pd.read_csv(SOURCE, usecols=cols, chunksize=20000):
        dates = pd.to_datetime(chunk.estimated_booking_date)
        parts.append(chunk.loc[(dates >= '2015-07-01') & (dates < '2016-11-01')].copy())
    df = pd.concat(parts, ignore_index=True)
    for c in ['estimated_booking_date','arrival_date','departure_date','outcome_date']:
        df[c] = pd.to_datetime(df[c])
    df = df.loc[df.reserved_room_type.isin(['A','D','F']) & df.lead_time.between(0,60) & df.total_nights.between(1,14)].copy()
    df['lead_time_log'] = np.log1p(df.lead_time)
    angle = 2 * np.pi * df["arrival_date"].dt.day_of_week / 7
    df['arrival_weekday_sin'], df['arrival_weekday_cos'] = np.sin(angle), np.cos(angle)
    for c in robust.CATEGORICAL_FEATURES:
        df[c] = df[c].fillna('Unknown').astype(str)
    df = df.sort_values(['estimated_booking_date','record_id']).set_index('record_id', drop=False)
    check('Unique source IDs', df.index.is_unique)
    check('Valid reconstructed features', not df[features].isna().any().any() and np.isfinite(df[robust.NUMERIC_FEATURES]).all().all())
    check('Reconstructed dates', (df.arrival_date-pd.to_timedelta(df.lead_time,unit='D')).equals(df.estimated_booking_date) and (df.arrival_date+pd.to_timedelta(df.total_nights,unit='D')).equals(df.departure_date))
    check('Outcome chronology', ((df.outcome_date>=df.estimated_booking_date)&(df.outcome_date<=df.departure_date)).all())
    original = {}
    for part in ['train','validation']:
        meta = pd.read_csv(FE / f'metadata_{part}.csv')
        x = pd.read_csv(FE / f'X_{part}.csv')
        y = pd.read_csv(FE / f'y_{part}.csv')
        aligned = df.loc[meta.record_id]
        check(f'{part} alignment', len(x)==len(y)==len(meta) and meta.record_id.is_unique and np.array_equal(y['is_canceled'],aligned.is_canceled) and np.array_equal(meta.is_canceled,aligned.is_canceled))
        check(f'{part} numeric features', close(x[robust.NUMERIC_FEATURES],aligned[robust.NUMERIC_FEATURES]))
        check(f'{part} categorical features', np.array_equal(x[robust.CATEGORICAL_FEATURES].astype(str),aligned[robust.CATEGORICAL_FEATURES]))
        original[part] = aligned
    pop_rows=[]
    populations={}
    evaluations={}
    for row in data['training_population'].itertuples(index=False):
        cutoff=pd.Timestamp(row.cutoff)
        historical=df.estimated_booking_date<cutoff
        maturity=(df.estimated_booking_date<cutoff-pd.Timedelta(days=74)) if row.maturity_method=='fixed_gap' else (df.departure_date<cutoff)
        train=df.loc[historical&maturity]
        recent=train.loc[train.estimated_booking_date>=cutoff-pd.Timedelta(days=90)]
        prior=recent.is_canceled.mean() if len(recent)>=100 else train.is_canceled.mean()
        key=(row.period,row.fold,row.maturity_method)
        populations[key]=(train,prior)
        ev=original['validation'] if row.period=='validation' else original['train'].loc[original['train'].estimated_booking_date.between(cutoff,cutoff+pd.offsets.MonthBegin(1),inclusive='left')]
        evaluations[(row.period,row.fold)]=ev
        check(f'Population {key}', len(train)==row.training_records and train.is_canceled.sum()==row.training_cancelled and len(recent)==row.recent_records and close(prior,row.recent_prior) and close(train.is_canceled.mean(),row.global_prior) and len(ev)==row.evaluation_records and train.outcome_date.lt(cutoff).all() and train.departure_date.lt(cutoff).all() and not set(train.index)&set(ev.index))
        pop_rows.append(dict(period=row.period,fold=row.fold,method=row.maturity_method,records=len(train),recent_prior=prior,latest_outcome=train.outcome_date.max()))
    for period,fold in evaluations:
        fixed=populations[(period,fold,'fixed_gap')][0]
        planned=populations[(period,fold,'planned_departure')][0]
        check(f'Maturity subset {period} {fold}', set(fixed.index)<=set(planned.index))
    fixed=populations[('validation',0,'fixed_gap')][0]
    planned=populations[('validation',0,'planned_departure')][0]
    check('Final training populations', len(fixed)==12594 and len(planned)==14803 and set(fixed.index)==set(original['train'].index))
    save(pop_rows,'populations')
    metric_rows=[]
    for period in ['cv','validation']:
        metrics=data['cv_fold_metrics' if period=='cv' else 'validation_metrics']
        predictions=data[period+'_predictions']
        check(f'{period} candidate inventory', len(metrics)==(140 if period=='cv' else 28) and not metrics.duplicated(['fold','candidate']).any() and predictions.groupby(['fold','candidate']).ngroups==len(metrics))
        for row in metrics.itertuples(index=False):
            group=predictions.loc[(predictions.fold==row.fold)&(predictions.candidate==row.candidate)].set_index('record_id')
            ev=evaluations[(period,row.fold)]
            check(f'{period} {row.fold} {row.candidate} prediction integrity', group.index.is_unique and set(group.index)==set(ev.index) and len(group)==row.records and np.array_equal(group.actual_cancelled,ev.loc[group.index].is_canceled) and group.p_cancel.between(0,1).all() and close(group.p_cancel+group.p_show,1))
            y=group.actual_cancelled; p=group.p_cancel
            b=brier_score_loss(y,p); auc=roc_auc_score(y,p); loss=log_loss(y,np.clip(p,1e-7,1-1e-7),labels=[0,1])
            ref=brier_score_loss(y,np.full(len(y),populations[(period,row.fold,'fixed_gap')][0].is_canceled.mean()))
            check(f'{period} {row.fold} {row.candidate} metrics', close([b,auc,loss,ref,1-b/ref],[row.brier_score,row.roc_auc_score if hasattr(row,'roc_auc_score') else row.roc_auc,row.log_loss,row.reference_brier,row.brier_skill]))
            metric_rows.append(dict(period=period,fold=row.fold,candidate=row.candidate,records=len(y),brier=b,roc_auc=auc,log_loss=loss,brier_skill=1-b/ref,observed_rate=y.mean(),predicted_rate=p.mean()))
    save(metric_rows,'metrics')
    cv=pd.DataFrame(metric_rows).query("period == 'cv'")
    ranking=[]
    for candidate,g in cv.groupby('candidate'):
        ranking.append(dict(candidate=candidate,weighted_brier=np.average(g.brier,weights=g.records),mean_brier=g.brier.mean(),mean_log_loss=g.log_loss.mean()))
    rank=pd.DataFrame(ranking).sort_values(['weighted_brier','mean_brier','mean_log_loss','candidate'])
    check('Frozen ML selection reproduced', rank.loc[rank.candidate.str.contains('__alpha_')].iloc[0].candidate==selection['best_ml'])
    check('Frozen baseline selection reproduced', rank.loc[~rank.candidate.str.contains('__alpha_')].iloc[0].candidate==selection['best_baseline'])
    save(rank,'ranking')
    replay=[]
    for row in artifacts.itertuples(index=False):
        path=ROOT / row.artifact_path
        check(f'{row.candidate} artifact hash', digest(path)==row.sha256)
        # Only load locally generated, trusted joblib files.
        artifact=joblib.load(path)
        train,prior=populations[('validation',0,artifact['maturity_method'])]
        check(f'{row.candidate} artifact metadata', artifact['candidate']==row.candidate and artifact['features']==features and artifact['training_records']==len(train)==row.training_records and artifact['training_cutoff']=='2016-07-01' and close(artifact['alpha'],row.alpha) and close(artifact['historical_prior'],prior) and close(row.historical_prior,prior))
        pipeline=artifact['pipeline']
        ev=original['validation']
        raw=pipeline.predict_proba(ev[features])[:,list(pipeline.classes_).index(1)]
        p=artifact['alpha']*raw+(1-artifact['alpha'])*prior
        stored=data['validation_predictions'].query('candidate == @row.candidate').set_index('record_id').loc[ev.index,'p_cancel']
        error=float(np.max(np.abs(p-stored.to_numpy())))
        check(f'{row.candidate} saved prediction replay', close(p,stored),f'max error={error:.3g}')
        replay.append(dict(candidate=row.candidate,records=len(ev),max_absolute_error=error,brier=brier_score_loss(ev.is_canceled,p)))
    save(replay,'artifact_replay')
    fold4=cv.loc[(cv.fold==4)&cv.candidate.isin(selection['shortlist'])].copy()
    fold4['calibration_bias']=fold4.predicted_rate-fold4.observed_rate
    save(fold4,'fold4_diagnostics')
    for path,h in before.items():
        check(f'Unchanged {path.relative_to(ROOT)}',digest(path)==h)
    print('No model fitting, calibration or reserved test evaluation performed.')


if __name__=='__main__':
    TABLES.mkdir(parents=True,exist_ok=True)
    try:
        main()
    finally:
        save(checks,'checks')
        print(pd.DataFrame(checks).status.value_counts().to_string() if checks else 'No checks completed')
