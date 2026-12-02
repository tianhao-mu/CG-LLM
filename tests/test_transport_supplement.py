from datetime import timedelta
from copy import deepcopy

from experiments.transport_supplement.schema import task_errors
from experiments.transport_supplement.search import assess_request, bounded_search
from experiments.transport_supplement.simulation import generate_stream, run_batch
from src.policy.engine import RuleEngine
from src.policy.facts import ApprovedOp, TemporaryZone


def clean_request():
    req=generate_stream(0,1,'uniform','flexible')[0]
    req.context.temporary_zones=[]
    return req


def temporary_block(req):
    return TemporaryZone(zone_id='closure',name='test closure',coordinates=req.context.area_coordinates,
                         active_start=req.facts.time_start-timedelta(minutes=30),
                         active_end=req.facts.time_end+timedelta(minutes=30),alt_floor_m=0,alt_ceiling_m=120)


def test_reproducible_inputs_and_density_prefix():
    small=generate_stream(1,30,'hotspot','tight');large=generate_stream(1,60,'hotspot','tight')
    assert small[0].model_dump()==generate_stream(1,30,'hotspot','tight')[0].model_dump()
    assert [r.facts.model_dump() for r in small]==[r.facts.model_dump() for r in large[:30]]
    assert all(not task_errors(r.facts,r.facts,r.bounds) for r in small)
    assert all(r.context.submitted_at.day==14 and r.context.submitted_at.hour<12 for r in large)


def test_strict_intersection_remains_rejected_for_all_search_modes():
    req=clean_request();f=req.facts
    req.context.approved_ops=[ApprovedOp(op_id='existing',coordinates=req.context.area_coordinates,
           altitude_min_m=f.altitude_min_m,altitude_max_m=f.altitude_max_m,time_start=f.time_start,time_end=f.time_end)]
    for mode in ('no_adjust','time_only','altitude_only','joint','legacy_unbounded'):
        out=assess_request(RuleEngine(geofence_path=None),f,req.context,req.bounds,mode)
        assert out['decision']=='REJECT'
        assert out['reason']=='policy_reject'
        assert not out['repair_eligible']
        assert out['modification'] is None


def test_task_window_blocks_legacy_out_of_window_repair():
    req=clean_request();req.context.temporary_zones=[temporary_block(req)]
    req.bounds.earliest_start=req.facts.time_start-timedelta(minutes=15)
    req.bounds.latest_end=req.facts.time_end+timedelta(minutes=15)
    eng=RuleEngine(geofence_path=None)
    bounded=assess_request(eng,req.facts,req.context,req.bounds,'joint')
    legacy=assess_request(eng,req.facts,req.context,req.bounds,'legacy_unbounded')
    assert bounded['repair_eligible'] and bounded['decision']=='REJECT'
    assert legacy['decision']=='MODIFY'
    assert abs(legacy['modification']['time_shift_min'])>15


def test_no_silent_band_narrowing_and_time_only_cannot_change_height():
    req=clean_request();req.facts.altitude_min_m=40;req.facts.altitude_max_m=140
    req.bounds.min_altitude_m=0;req.bounds.max_altitude_m=160;req.bounds.min_band_m=100
    eng=RuleEngine(geofence_path=None)
    for mode in ('joint','time_only','altitude_only'):
        out=assess_request(eng,req.facts,req.context,req.bounds,mode)
        assert out['decision']=='REJECT'
    assert assess_request(eng,req.facts,req.context,req.bounds,'legacy_unbounded')['decision']=='MODIFY'


def test_pruned_search_matches_exhaustive_same_candidate_set():
    req=clean_request();req.context.temporary_zones=[temporary_block(req)]
    eng=RuleEngine(geofence_path=None)
    best,stats=bounded_search(eng,req.facts,req.context,req.bounds)
    oracle,fullstats=bounded_search(eng,req.facts,req.context,req.bounds,exhaustive=True)
    assert best is not None and best==oracle
    assert stats['candidates_examined']<fullstats['candidates_examined']


def test_accepted_plan_changes_next_request_and_each_mode_has_own_state():
    first=clean_request();second=first.model_copy(deep=True)
    second.case_id+='-next';second.context.case_id=second.case_id;second.sequence_index=1
    records,_=run_batch([first,second],'joint')
    assert records[0]['arranged']
    assert records[1]['previously_committed']==1 and records[1]['decision']=='REJECT'
    again,_=run_batch([first,second],'joint')
    assert [r['decision'] for r in records]==[r['decision'] for r in again]
    assert first.context.approved_ops==[]


def test_external_validation_is_not_an_admission_oracle():
    req=clean_request();facts=req.facts.model_copy(update={'time_end':req.facts.time_end+timedelta(minutes=10)})
    next_req=req.model_copy(deep=True);next_req.case_id+='-next';next_req.context.case_id=next_req.case_id
    extracted={req.case_id:facts,next_req.case_id:req.facts}
    records,_=run_batch([req,next_req],'joint',extracted)
    assert records[0]['proposed_arranged'] and not records[0]['arranged']
    assert records[0]['task_errors']
    assert records[1]['previously_committed']==1


def test_known_task_bounds_apply_to_unchanged_proposal_without_reference_gate():
    req=clean_request();facts=req.facts.model_copy(update={'time_start':req.facts.time_start+timedelta(hours=3),
                                                         'time_end':req.facts.time_end+timedelta(hours=3)})
    out=assess_request(RuleEngine(geofence_path=None),facts,req.context,req.bounds,'joint')
    assert out['decision']=='REJECT' and out['reason']=='task_bounds'
    legacy=assess_request(RuleEngine(geofence_path=None),facts,req.context,req.bounds,'legacy_unbounded')
    assert legacy['decision']=='APPROVE'


def test_missing_extraction_does_not_fall_back_to_reference_and_conditions_do_not_fly():
    req=clean_request()
    records,_=run_batch([req],'joint',{})
    assert records[0]['decision']=='ESCALATE' and not records[0]['proposed_arranged']
    f=req.facts.model_copy(update={'pilot_license':None})
    records,_=run_batch([req],'joint',{req.case_id:f})
    assert records[0]['decision']=='MODIFY' and records[0]['conditions']
    assert not records[0]['proposed_arranged']


def test_irrelevant_metadata_mismatch_does_not_invalidate_operational_plan():
    req=clean_request()
    facts=req.facts.model_copy(update={'uas_class':None,'agri_operating_certificate':None,
                                      'emergency':None,'airworthiness_certificate':None})
    records,_=run_batch([req],'joint',{req.case_id:facts})
    assert records[0]['proposed_arranged'] and records[0]['arranged']
    assert records[0]['independent_check']['valid']


def test_false_credential_extraction_does_not_hide_actual_noncompliance():
    req=clean_request();req.facts.pilot_license=False
    facts=req.facts.model_copy(update={'pilot_license':True})
    records,_=run_batch([req],'joint',{req.case_id:facts})
    assert records[0]['proposed_arranged'] and not records[0]['arranged']
    assert not records[0]['independent_check']['valid']
    assert records[0]['current_policy_valid'] is False
