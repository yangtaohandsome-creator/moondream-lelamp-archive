"""Fixed temporal baselines. No clip label is converted into frame truth."""
from __future__ import annotations
import collections,math,statistics

def fixed_frame_fusion(frame_results, minimum_votes=None):
    """Majority of *all sampled frames*, including abstentions; freeze before test.

    Input per-frame canonical labels come from the same frozen lexical parser. This
    baseline cannot infer action direction (putting on versus taking off) from static
    states and must not be represented as a native video API.
    """
    n=len(frame_results);threshold=minimum_votes if minimum_votes is not None else n//2+1
    if threshold<1:raise ValueError('minimum_votes must be >=1')
    votes=collections.Counter(a for r in frame_results for a in set(r.get('positive',[])) if not r.get('abstained'))
    return {'positive':sorted(a for a,v in votes.items() if v>=threshold),'votes':dict(votes),'n_frames':n,
            'minimum_votes':threshold,'temporal_mode':'independent_frames_fixed_majority',
            'abstained_frames':sum(bool(r.get('abstained')) for r in frame_results)}

def stream_metrics(results,episodes,source_duration_s,wall_origin_s=0.0):
    """Evaluate new-frame results and action discovery on a real-time source clock.

    wall_origin_s is when source time zero would have arrived. Queueing, smoothing,
    missed frames and model delay remain in result_wall_s. FP/hour here counts result
    events (not independent incidents) and reports actual negative exposure.
    """
    if source_duration_s<=0:raise ValueError('positive source duration required')
    evaluated=[r for r in results if not r.get('dropped') and r.get('is_new_frame',True)]
    age=[r['result_wall_s']-(wall_origin_s+r['source_time_s']) for r in evaluated]
    if any(x<-.001 for x in age):raise ValueError('clock origin gives negative result age')
    discovered=[]
    for ep in episodes:
        matching=[r for r in evaluated if ep['start_s']<=r['source_time_s']<=ep['end_s'] and ep['action'] in r.get('positive',[])]
        first=min((r['result_wall_s'] for r in matching),default=None)
        discovered.append({**ep,'missed':first is None,'discovery_delay_s':None if first is None else first-(wall_origin_s+ep['start_s'])})
    labels=sorted({e['action'] for e in episodes}|{a for r in evaluated for a in r.get('positive',[])})
    false={}
    for action in labels:
        ranges=sorted((e['start_s'],e['end_s']) for e in episodes if e['action']==action)
        merged=[]
        for a,b in ranges:
            if merged and a<=merged[-1][1]:merged[-1]=(merged[-1][0],max(b,merged[-1][1]))
            else:merged.append((a,b))
        pos=sum(b-a for a,b in merged);neg=max(0,source_duration_s-pos)
        n=sum(action in r.get('positive',[]) and not any(a<=r['source_time_s']<=b for a,b in merged) for r in evaluated)
        false[action]={'false_positive_result_events':n,'negative_exposure_s':neg,'false_positive_result_events_per_hour':n*3600/neg if neg else None}
    age.sort()
    return {'n_input_frames':len(results),'n_new_frame_results':len(evaluated),'dropped_frames':sum(bool(r.get('dropped')) for r in results),
            'drop_fraction':sum(bool(r.get('dropped')) for r in results)/len(results) if results else None,
            'effective_new_frame_results_per_source_second':len(evaluated)/source_duration_s,
            'result_age_p50_s':statistics.median(age) if age else None,'result_age_p95_s':age[max(0,math.ceil(.95*len(age))-1)] if age else None,
            'episodes':discovered,'missed_episode_fraction':sum(x['missed'] for x in discovered)/len(discovered) if discovered else None,
            'false_positive_events':false,'limitations':'FP events are correlated repeated outputs, not incident-level FP/hour; short negative exposure is unstable.'}
