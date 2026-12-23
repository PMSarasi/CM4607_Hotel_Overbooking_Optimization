"""Stage 09D: read-only integrated validation of Stage 09 artifacts."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'results' / 'optimization'


def validate(folder=OUTPUT):
    folder = Path(folder)
    paths = {k: folder / v for k, v in {
        'environment': 'hotel_environment_config.json',
        'candidates': 'optimization_candidates.csv',
        'instances': 'optimization_instances.json',
        'simulation': 'scenario_simulation_config.json',
        'archive': 'monte_carlo_scenarios.npz'}.items()}
    checks = []

    def check(name, condition):
        passed = bool(condition)
        checks.append({'check': name, 'status': 'PASS' if passed else 'FAIL'})
        print(f"[{'PASS' if passed else 'FAIL'}] {name}")
        if not passed:
            raise ValueError(name)

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def close(a, b):
        return np.allclose(a, b, atol=1e-10, rtol=0)

    for key, path in paths.items():
        check(f'{key}: exists', path.is_file())
    before = {k: digest(p) for k, p in paths.items()}
    e, i, s = [json.loads(paths[k].read_text(encoding='utf-8'))
               for k in ('environment', 'instances', 'simulation')]
    for name, meta, status in [
        ('09A', e, 'hotel_environment_initialized'),
        ('09B', i, 'optimization_instances_initialized'),
        ('09C', s, 'monte_carlo_simulation_complete')]:
        check(f'{name}: completed', meta['status'] == status)
        check(f'{name}: recorded checks consistent',
              meta['validation_checks_failed'] == 0 and
              len(meta['validation_checks']) == meta['validation_checks_passed'] and
              all(x['status'] == 'PASS' for x in meta['validation_checks']))
    for key in ('environment', 'candidates', 'instances', 'archive'):
        field = {'environment':'environment_config_sha256', 'candidates':'candidate_sha256',
                 'instances':'instance_config_sha256', 'archive':'archive_sha256'}[key]
        check(f'{key}: simulation hash matches', before[key] == s[field])
    check('09B source hashes match', i['candidate_sha256'] == before['candidates'] and
          i['environment_config_sha256'] == before['environment'])
    c = pd.read_csv(paths['candidates'], parse_dates=['arrival_date','departure_date','estimated_booking_date'])
    ids = c.record_id.tolist()
    cfg = e['configuration']
    n = len(c)
    rooms = e['room_type_order']
    dates = pd.DatetimeIndex(pd.to_datetime(i['planning_nights']))
    h = len(dates)
    check('Candidate population and order', n == cfg['target_candidate_count'] == i['candidate_count'] == s['candidate_count'] and c.record_id.is_unique and ids == i['candidate_record_order'] == s['candidate_record_order'])
    allowed = 'record_id estimated_booking_date arrival_date departure_date reserved_room_type lead_time total_nights total_guests simulated_nightly_rate simulated_stay_revenue p_cancel p_show p_cancel_raw p_show_raw p_cancel_historical p_show_historical calibration_extrapolation_flag probability_basis'.split()
    check('Exact outcome-free schema', c.columns.tolist() == allowed == i['candidate_columns'] and c.notna().all().all())
    check('Decision assumptions preserved', i['decision_model']['actual_outcomes_used'] is False and i['decision_model']['historical_online_reconstruction'] is False and s['scenario_generation']['actual_outcomes_used'] is False and s['scenario_generation']['evaluation_used_for_optimization'] is False and set(c.probability_basis) == {'estimated_booking_time_unconditional'})
    check('Planning horizon', h == cfg['planning_horizon_days'] and dates.equals(pd.date_range(dates[0], periods=h)))
    occ = ((dates.to_numpy()[None,:] >= c.arrival_date.to_numpy()[:,None]) & (dates.to_numpy()[None,:] < c.departure_date.to_numpy()[:,None])).astype(np.int64)
    ri = c.reserved_room_type.map({r:j for j,r in enumerate(rooms)}).to_numpy()
    check('Room indices', np.array_equal(ri, i['candidate_room_indices']))
    check('Complete stays', np.array_equal(occ, i['candidate_occupancy_matrix']) and np.array_equal(occ.sum(1), c.total_nights) and occ.sum() == i['candidate_total_room_nights'])
    check('Chronology and scope', np.array_equal((c.arrival_date-c.estimated_booking_date).dt.days,c.lead_time) and c.lead_time.between(0,60).all() and c.total_nights.between(1,14).all())
    check('Simulated economics', close(c.simulated_nightly_rate,c.reserved_room_type.map(e['nightly_rates'])) and close(c.simulated_stay_revenue,c.simulated_nightly_rate*c.total_nights))
    def demand(x):
        return np.stack([x[:,ri==j].astype(np.int64) @ occ[ri==j] for j in range(len(rooms))],axis=1)
    requested = demand(np.ones((1,n),dtype=int))[0]
    capacities = {}
    for name, instance in i['instances'].items():
        physical, committed, available = [np.asarray(instance[k]) for k in ('physical_capacity_matrix','committed_occupancy_matrix','available_capacity_matrix')]
        capacities[name] = available
        check(f'{name}: capacity accounting', physical.shape == committed.shape == available.shape == (len(rooms),h) and np.array_equal(physical, np.broadcast_to(np.array([e['reference_room_capacities'][r] for r in rooms])[:,None],physical.shape)) and np.array_equal(physical,committed+available) and np.all(committed>=0) and np.all(available>0))
        excess = np.maximum(requested-available,0)
        check(f'{name}: all-show demand', np.array_equal(requested,instance['requested_demand_matrix']) and excess.sum()==instance['all_show_excess_room_nights'] and bool(not excess.any())==instance['all_show_accept_all_feasible'])
        ref = instance['feasible_reference']; x=np.asarray(ref['chromosome'])
        check(f'{name}: feasible reference', x.shape==(n,) and np.isin(x,[0,1]).all() and x.sum()==ref['accepted_count'] and n-x.sum()==ref['rejected_count'] and np.all(demand(x[None,:])[0]<=available))
    check('Pressure ordering', np.all(capacities['low']>=capacities['moderate']) and np.all(capacities['moderate']>=capacities['high']))
    q=c.p_show.to_numpy(); shift=s['adverse_show_probability_shift']; rho=s['latent_gaussian_correlation']
    check('Frozen stress assumptions', shift==0.05 and rho==0.25 and s['random_seed']==cfg['random_seed']==42)
    for suffix in ('','_raw','_historical'):
        p=c['p_show'+suffix].to_numpy(); cancel=c['p_cancel'+suffix].to_numpy()
        check(f'Probability bounds and complement {suffix or "calibrated"}', np.all((p>=0)&(p<=1)) and np.all((cancel>=0)&(cancel<=1)) and close(p+cancel,1))
    probs={'independent':q,'correlated':q,'adverse':np.clip(q+shift,0,1),'correlated_adverse':np.clip(q+shift,0,1),'raw':c.p_show_raw.to_numpy(),'historical':c.p_show_historical.to_numpy()}
    partitions=('optimization','evaluation')
    keys={f'{part}__{name}' for part in partitions for name in probs}
    diagnostics={(d['scenario_configuration'],d['instance']):d for d in s['accept_all_capacity_diagnostics']}
    check('Diagnostic coverage', len(diagnostics)==len(s['accept_all_capacity_diagnostics'])==18 and set(diagnostics)=={(name,level) for name in probs for level in capacities})
    with np.load(paths['archive'],allow_pickle=False) as a:
        check('Archive schema', set(a.files)==keys|{'candidate_record_ids'}|{f'probability__{name}' for name in probs})
        check('Archive IDs', a['candidate_record_ids'].tolist()==ids)
        for name,p in probs.items():
            check(f'{name}: source probabilities',close(a['probability__'+name],p))
        for part,seed in zip(partitions,np.random.SeedSequence(s['random_seed']).spawn(2)):
            count=cfg[part+'_scenarios']; rng=np.random.default_rng(seed)
            check(f'{part}: seed and sample count',list(seed.spawn_key)==s['random_streams'][part]['spawn_key'] and count==s[part+'_scenarios'])
            z=rng.standard_normal((count,n)); g=rng.standard_normal((count,1))
            u=ndtr(z); v=ndtr(np.sqrt(rho)*g+np.sqrt(1-rho)*z)
            for name,p in probs.items():
                key=f'{part}__{name}'; x=a[key]; p=a['probability__'+name]
                check(f'{key}: shape and binary values',x.shape==(count,n) and list(x.shape)==s['scenario_array_shapes'][key] and x.dtype==np.uint8 and np.isin(x,[0,1]).all())
                check(f'{key}: exact seed replay',np.array_equal(x,(v if name.startswith('correlated') else u)<p))
                totals=x.sum(1); stats=s['statistical_summaries'][key]
                check(f'{key}: statistical replay',close([p.sum(),totals.mean(),totals.std(ddof=1),abs(x.mean(0)-p).mean()],[stats['expected_showing_reservations'],stats['simulated_mean_showing_reservations'],stats['showing_reservations_sd'],stats['marginal_probability_mae']]))
                d=demand(x)
                check(f'{key}: room-night reconciliation',np.array_equal(d.sum((1,2)),x.astype(np.int64)@c.total_nights.to_numpy()) and np.all(d<=requested))
                if part=='optimization':
                    for level,cap in capacities.items():
                        excess=np.maximum(d-cap,0).sum((1,2)); saved=diagnostics[name,level]
                        check(f'{key}/{level}: overload replay',close([(excess>0).mean(),excess.mean(),excess.max()],[saved['accept_all_overload_probability'],saved['mean_excess_room_nights'],saved['maximum_excess_room_nights']]))
            check(f'{part}: adverse nesting',np.all(a[part+'__adverse']>=a[part+'__independent']) and np.all(a[part+'__correlated_adverse']>=a[part+'__correlated']))
    for key,path in paths.items():
        check(f'{key}: unchanged',digest(path)==before[key])
    report={'stage':'09D','status':'integrated_validation_complete','validation_checks_passed':len(checks),'validation_checks_failed':0,'validation_checks':checks,'protected_input_sha256':before,'scenario_matrices_replayed':12,'capacity_diagnostics_replayed':18,'evaluation_used_for_optimization':False,'limitations':['Validation establishes internal consistency, not real-world predictive validity.','Capacity, economics and stress parameters are simulated assumptions.','Full-stay accommodation and relocation allocation remain Stage 10 tasks.']}
    (folder/'simulation_validation_summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(f'\nStage 09D complete: {len(checks)} passed, 0 failed.\nReady for Stage 10.')
    return report


if __name__=='__main__':
    validate()
