"""Stage 06: reproducible, maturity-safe booking cohorts and features."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / 'data/processed/city_hotel_optimization_preparation.csv'
OUT = ROOT / 'data/processed/feature_engineering'
TABLES = ROOT / 'results/tables'
ROOMS = ['A', 'D', 'F']
TARGET = 'is_canceled'
MAX_LEAD, MAX_STAY, BUFFER = 60, 14, 0
START = pd.Timestamp('2015-07-01')
END = pd.Timestamp('2017-08-31')
WINDOWS = {'train': (START, pd.Timestamp('2016-07-01')),
           'validation': (pd.Timestamp('2016-07-01'), pd.Timestamp('2016-11-01')),
           'calibration': (pd.Timestamp('2016-11-01'), pd.Timestamp('2017-03-01')),
           'test': (pd.Timestamp('2017-03-01'), END + pd.Timedelta(days=1))}
NUM = ['lead_time','lead_time_log','stays_in_weekend_nights','stays_in_week_nights','total_nights','adults','children','babies','total_guests','arrival_month_sin','arrival_month_cos','arrival_weekday_sin','arrival_weekday_cos']
CAT = ['reserved_room_type','meal','market_segment','distribution_channel','customer_type']
FEATURES = NUM + CAT
COMPACT = [c for c in FEATURES if c not in ['lead_time_log','total_nights','total_guests']]
DATES = ['estimated_booking_date','arrival_date','departure_date','outcome_date']

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    before = digest(INPUT)
    df = pd.read_csv(INPUT, low_memory=False)
    checks, reports = [], {}
    def check(name, condition):
        passed = bool(condition)
        checks.append({'check':name,'status':'PASS' if passed else 'FAIL'})
        if not passed:
            raise ValueError(f'Validation failed: {name}')
    def report(name, rows):
        reports[name] = pd.DataFrame(rows)
    for c in DATES:
        df[c] = pd.to_datetime(df[c], errors='raise')
    check('Unique record IDs', df.record_id.is_unique and df.record_id.notna().all())
    check('City Hotel only', df.hotel.eq('City Hotel').all())
    check('Operational eligibility', df.eligible_for_optimization.astype(str).str.lower().eq('true').all())
    check('Room categories', df.reserved_room_type.isin(ROOMS).all())
    check('Binary labels', df[TARGET].isin([0,1]).all())
    check('Valid dates', df[DATES].notna().all().all())
    check('Valid lead time', df.lead_time.ge(0).all())
    check('Positive stays and guests', (df.total_nights.gt(0)&df.total_guests.gt(0)).all())
    check('Valid ADR', (np.isfinite(df.adr)&df.adr.ge(0)).all())
    check('Booking date reconciliation', (df.arrival_date-df.estimated_booking_date).dt.days.eq(df.lead_time).all())
    check('Departure reconciliation', (df.departure_date-df.arrival_date).dt.days.eq(df.total_nights).all())
    check('Outcome chronology', df.outcome_date.ge(df.estimated_booking_date).all())
    check('Maturity assumption observed', df.outcome_date.le(df.departure_date).all())
    df = df.sort_values(['estimated_booking_date','record_id']).reset_index(drop=True)
    df['lead_time_log'] = np.log1p(df.lead_time)
    month = df.arrival_date.dt.month - 1
    weekday = df.arrival_date.dt.day_of_week
    for name, value, period in [('arrival_month',month,12),('arrival_weekday',weekday,7)]:
        df[name+'_sin'] = np.sin(2*np.pi*value/period)
        df[name+'_cos'] = np.cos(2*np.pi*value/period)
    for c in CAT:
        df[c] = df[c].fillna('Unknown').astype(str)
    check('Finite numerical predictors', np.isfinite(df[NUM].to_numpy(dtype=float)).all())
    check('No missing predictors', df[FEATURES].notna().all().all())
    check('Feature configuration sizes', len(FEATURES)==18 and len(COMPACT)==15)
    b = df.estimated_booking_date
    scope = df.lead_time.le(MAX_LEAD)&df.total_nights.le(MAX_STAY)
    coverage = b.ge(START)&b.le(END-pd.Timedelta(days=MAX_LEAD))
    df['nominal_partition'] = 'outside_coverage'
    df['partition'] = 'excluded'
    df['exclusion_reason'] = np.select([~scope,~coverage],['outside_operational_scope','outside_booking_coverage'],default='maturity_gap')
    gap = pd.Timedelta(days=MAX_LEAD+MAX_STAY+BUFFER)
    summaries, bias, availability, rooms, missing = [], [], [], [], []
    parts = {}
    for name,(lo,hi) in WINDOWS.items():
        nominal = b.ge(lo)&b.lt(hi)
        df.loc[nominal,'nominal_partition'] = name
        eligible = nominal&scope&coverage
        retained = eligible if name=='test' else eligible&b.lt(hi-gap)
        df.loc[retained,['partition','exclusion_reason']] = [name,'']
        s = df.loc[retained].copy()
        parts[name] = s
        check(name+' nonempty and both classes', len(s)>0 and s[TARGET].nunique()==2)
        check(name+' all rooms', set(s.reserved_room_type)==set(ROOMS))
        check(name+' scope and coverage', (scope&coverage).loc[s.index].all())
        unavailable = int(s.outcome_date.ge(hi).sum()) if name!='test' else 0
        if name!='test':
            check(name+' planned maturity', s.departure_date.add(pd.Timedelta(days=BUFFER)).lt(hi).all())
            check(name+' labels available', unavailable==0)
        availability.append({'partition':name,'nominal_records':int(nominal.sum()),'scope_and_coverage_records':int(eligible.sum()),'retained_records':len(s),'excluded_records':int(nominal.sum())-len(s),'unavailable_outcomes':unavailable if name!='test' else None})
        for label,mask in [('nominal',nominal),('scope_and_coverage',eligible),('retained',retained)]:
            t=df.loc[mask]; bias.append({'partition':name,'population':label,'records':len(t),'cancellation_rate_pct':100*t[TARGET].mean(),'mean_lead_time':t.lead_time.mean(),'mean_stay':t.total_nights.mean()})
        summaries.append({'partition':name,'records':len(s),'cancelled':int(s[TARGET].sum()),'non_cancelled':int(s[TARGET].eq(0).sum()),'cancellation_rate_pct':100*s[TARGET].mean(),'booking_min':s.estimated_booking_date.min(),'booking_max':s.estimated_booking_date.max(),'arrival_min':s.arrival_date.min(),'arrival_max':s.arrival_date.max(),'outcome_max':s.outcome_date.max()})
        for room,t in s.groupby('reserved_room_type'):
            rooms.append({'partition':name,'room_type':room,'records':len(t),'cancelled':int(t[TARGET].sum()),'non_cancelled':int(t[TARGET].eq(0).sum())})
        missing.extend({'partition':name,'feature':c,'missing':int(s[c].isna().sum())} for c in FEATURES)
    retained_ids = pd.concat([s.record_id for s in parts.values()])
    excluded = df.loc[df.partition.eq('excluded')]
    check('Disjoint retained IDs', retained_ids.is_unique)
    check('Full population reconciliation', len(retained_ids)+len(excluded)==len(df))
    check('Excluded IDs disjoint', not retained_ids.isin(excluded.record_id).any())
    for left,right in zip(list(parts),list(parts)[1:]):
        check(left+' before '+right, parts[left].estimated_booking_date.max()<parts[right].estimated_booking_date.min())
    positive = parts['train'].loc[parts['train'].adr.gt(0)]
    rates = positive.groupby('reserved_room_type').adr.agg(['count','median','max'])
    rates['upper_threshold'] = positive.groupby('reserved_room_type').adr.quantile(.99)
    check('Training rates for all rooms', set(rates.index)==set(ROOMS) and rates.notna().all().all())
    revenue, overlap = [], []
    train_hash = set(pd.util.hash_pandas_object(parts['train'][FEATURES],index=False))
    metadata = ['record_id',*DATES,'reserved_room_type','total_nights','adr','adr_upper_threshold','adjusted_adr','representative_adr','is_adr_adjusted','is_zero_rate_booking','raw_stay_revenue_proxy','adjusted_stay_revenue_proxy','representative_stay_revenue_proxy',TARGET]
    for name,s in parts.items():
        s['adr_upper_threshold']=s.reserved_room_type.map(rates.upper_threshold)
        s['adjusted_adr']=np.minimum(s.adr,s.adr_upper_threshold)
        s['representative_adr']=s.reserved_room_type.map(rates['median']).where(s.adr.gt(0),0)
        s['is_adr_adjusted']=s.adjusted_adr.lt(s.adr)
        s['is_zero_rate_booking']=s.adr.eq(0)
        for prefix,col in [('raw','adr'),('adjusted','adjusted_adr'),('representative','representative_adr')]:
            s[prefix+'_stay_revenue_proxy']=s[col]*s.total_nights
        check(name+' revenue finite', np.isfinite(s[['adjusted_adr','representative_adr','adjusted_stay_revenue_proxy','representative_stay_revenue_proxy']]).all().all())
        check(name+' zero rates preserved', s.loc[s.is_zero_rate_booking,['adjusted_adr','representative_adr']].eq(0).all().all())
        check(name+' clipping valid', s.adjusted_adr.le(s.adr).all() and s.adjusted_adr.le(s.adr_upper_threshold).all())
        check(name+' labels aligned', s[TARGET].equals(df.loc[s.index,TARGET]))
        for room,t in s.groupby('reserved_room_type'):
            revenue.append({'partition':name,'room_type':room,'records':len(t),'zero_rate':int(t.is_zero_rate_booking.sum()),'adjusted_records':int(t.is_adr_adjusted.sum()),'adjusted_pct':100*t.is_adr_adjusted.mean(),'original_mean':t.adr.mean(),'adjusted_mean':t.adjusted_adr.mean(),'representative_mean':t.representative_adr.mean()})
        h=pd.util.hash_pandas_object(s[FEATURES],index=False)
        overlap.append({'partition':name,'records':len(s),'unique_profiles':h.nunique(),'matching_train_profiles':int(h.isin(train_hash).sum()),'matching_pct':100*h.isin(train_hash).mean()})
    report('fe_partition_summary',summaries)
    report('fe_outcome_availability',availability)
    report('fe_outcome_availability_bias',bias)
    report('fe_partition_room_distribution',rooms)
    report('fe_partition_missing_values',missing)
    report('fe_training_adr_thresholds',rates.reset_index())
    report('fe_revenue_adjustment_summary',revenue)
    report('fe_predictor_profile_overlap',overlap)
    report('fe_feature_manifest',[{'feature':c,'type':'numerical' if c in NUM else 'categorical','compact':c in COMPACT,'engineered':True} for c in FEATURES])
    report('fe_feature_governance',[{'column':c,'role':'predictor' if c in FEATURES else 'target' if c==TARGET else 'excluded_from_predictors'} for c in df.columns])
    report('fe_population_coverage',df.groupby(['partition','exclusion_reason'],dropna=False).agg(records=('record_id','size'),cancelled=(TARGET,'sum'),mean_lead_time=('lead_time','mean')).reset_index())
    # Broad planned-departure alternative is descriptive, not a fitted experiment.
    broad=[]
    for name,(lo,hi) in WINDOWS.items():
        if name=='test': continue
        mask=b.ge(lo)&b.lt(hi)&df.departure_date.lt(hi)
        t=df.loc[mask]
        broad.append({'partition':name,'records':len(t),'mean_lead_time':t.lead_time.mean(),'cancellation_rate_pct':100*t[TARGET].mean(),'unavailable_outcomes':int(t.outcome_date.ge(hi).sum())})
    report('fe_broad_maturity_sensitivity',broad)
    after=digest(INPUT)
    check('Input SHA256 unchanged',before==after)
    report('fe_input_integrity',[{'sha256_before':before,'sha256_after':after,'unchanged':before==after}])
    report('fe_validation_results',checks)
    config={'primary_population':'City Hotel A/D/F, lead time 0–60 days, stay 1–14 nights','room_types':ROOMS,'target':TARGET,'target_definition':'Cancellation or no-show','numerical_features':NUM,'categorical_features':CAT,'feature_columns':FEATURES,'compact_feature_columns':COMPACT,'feature_configurations':{'compact':COMPACT,'engineered':FEATURES},'partition_date':'estimated_booking_date','validation_start':'2016-07-01','calibration_start':'2016-11-01','test_start':'2017-03-01','max_lead_time':MAX_LEAD,'max_stay':MAX_STAY,'maturity_buffer_days':BUFFER,'maturity_gap_days':gap.days,'booking_coverage_start':str(START.date()),'booking_coverage_end':str((END-pd.Timedelta(days=MAX_LEAD)).date()),'adr_upper_quantile':.99,'training_adr_thresholds':rates.upper_threshold.to_dict(),'training_room_medians':rates['median'].to_dict(),'partition_sizes':{k:len(v) for k,v in parts.items()},'deferred_records':len(excluded),'outcome_availability_policy':'Fixed outcome-independent cohort gaps; actual outcome date used only for validation','zero_rate_policy':'Preserve zero in all revenue representations','limitations':['Restricted population; do not extrapolate to longer lead times or stays.','Booking dates and booking-time attributes are historical proxies.','Historical ADR is not verified booking-time price.','Dataset previously explored; test is chronological, not completely untouched.','Broad maturity sensitivity is descriptive only.']}
    OUT.mkdir(parents=True,exist_ok=True); TABLES.mkdir(parents=True,exist_ok=True)
    for name,s in parts.items():
        s[FEATURES].to_csv(OUT/f'X_{name}.csv',index=False)
        s[[TARGET]].to_csv(OUT/f'y_{name}.csv',index=False)
        s[metadata].to_csv(OUT/f'metadata_{name}.csv',index=False)
    assignment=['record_id','estimated_booking_date','outcome_date','nominal_partition','partition','exclusion_reason',TARGET]
    df[assignment].to_csv(OUT/'partition_assignments.csv',index=False)
    excluded[assignment].to_csv(OUT/'deferred_records.csv',index=False)
    (OUT/'feature_configuration.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    for name,t in reports.items(): t.to_csv(TABLES/f'{name}.csv',index=False)
    print('STAGE 06 – REVISED FEATURE ENGINEERING')
    print(pd.DataFrame(summaries).to_string(index=False))
    print('\nPopulation coverage:\n',reports['fe_population_coverage'].to_string(index=False))
    print('\nTraining ADR rates:\n',rates.to_string())
    print(f'\n{len(checks)} validation checks passed. {len(reports)} audit tables saved.')
    print(f'Retained: {len(retained_ids):,}; excluded: {len(excluded):,}; input unchanged: {before==after}')

if __name__=='__main__':
    main()
