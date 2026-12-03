"""Small development-only temporal feasibility probe; collect raw answers then stop."""
import copy
import hashlib
import json
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parent
DATA=Path('/media/yangyue/新加卷/moondream_round2_20261106')
CONFIGS=['md2_apr_qat4_cuda','md2_apr_ptq4_cuda','md2_gguf_q4_cuda','md2_gguf_q8_cuda',
         'md2_apr_cpu','md2_jun_cpu','md31_q4_cpu']
# All five are already-reviewed development sources; no sealed test is opened.
CASES=[('49QXY','clothing','taking_off'),('95HQC','clothing','taking_off'),
       ('LU3SU','clothing','putting_on'),('EDXBD','posture','standing_up'),
       ('ITJIY','posture','standing_up')]
INVERSE=dict(putting_on='taking_off',taking_off='putting_on',standing_up='sitting_down',sitting_down='standing_up')


def read(path):return json.loads(Path(path).read_text())
def rows(path):return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()] if Path(path).exists() else []
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare():
    from dataset_sources.build_extended_suites import montage
    from evaluation.manifest import validate
    frozen=ROOT/'frozen/temporal_pilot.freeze.json'
    if frozen.exists():
        value=read(frozen);assert value['manifest_sha256']==sha(value['manifest_path']);return value
    original=ROOT/'frozen/temporal.questions.jsonl';source_freeze=read(ROOT/'frozen/temporal.freeze.json')
    assert sha(original)==source_freeze['manifest_sha256']
    source=rows(original);output=[]
    directions={e['video_id']:e for e in read(ROOT/'dataset_sources/directional_evidence.verified.json')['entries']}
    for vid,kind,forward in CASES:
        seq=next(q for q in source if q['scene_id']=='charades_'+vid and q['condition']=='ordered_montage5_total_756')
        assert seq['split']=='dev'
        paths=seq['tags']['source_image_paths']
        assert len(paths)==5
        for path,digest in zip(paths,seq['tags']['source_image_sha256']):assert sha(path)==digest
        if kind=='clothing':assert directions[vid]['single_target_identity_visually_supported']
        prompt=('The numbered panels show the same person over time, ordered 1 to 5. '
            'Compare the beginning and end. What visible change happens to '+
            ('the upper-body clothing? Start with exactly one label: putting_on, taking_off, no_change, or unclear. '
             if kind=='clothing' else 'the seated/standing posture? Start with exactly one label: standing_up, sitting_down, no_change, or unclear. ')+
            'Then give one short reason based on the visible frames. Do not infer a change from a single pose.')
        variants=[('forward',paths,forward),('reverse',list(reversed(paths)),INVERSE[forward]),
                  ('repeat_first',[paths[0]]*5,'no_change'),('repeat_last',[paths[-1]]*5,'no_change')]
        for condition,frames,expected in variants:
            dest=DATA/'inputs/temporal_pilot'/f'{vid}__{condition}.png'
            size,panels=montage(frames,list(range(5)),dest,756)
            q=copy.deepcopy(seq)
            q.update(question_id=f'{vid}__temporal_pilot__{condition}',suite='temporal',condition=condition,
                task='uncertainty',question=prompt,image_path=str(dest),image_sha256=sha(dest),max_tokens=48,
                answer_spec=dict(determinable=True,expected_label=expected,
                    evaluation='User-requested analysis after collection; do not auto-rank or auto-expand'))
            q['tags'].update(pilot=True,pilot_case_kind=kind,temporal_mode='ordered_montage',
                n_source_frames=5,n_engine_input_images=1,source_image_paths=frames,
                source_frame_indices=[paths.index(p) for p in frames],
                source_image_sha256=[sha(p) for p in frames],input_longest_edge=max(size),
                actual_width=size[0],actual_height=size[1],actual_pixels=size[0]*size[1],panel_content_pixels=panels,
                expected_direction_source='reviewed same-person visual evidence; reversed order flips change; identical panels certify no_change')
            q['tags']['source_timestamps_s']=[seq['tags']['source_timestamps_s'][paths.index(p)] for p in frames]
            q['annotation'].update(level='synthetic_verifiable',reviewer='root',reviewer_type='assistant_visual',
                reviewed_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'),review_artifact=seq['image_path'],
                review_scope='Same-person first/last visual state rechecked before pilot inference; constructed order/repetition has deterministic expected labels',
                expected_label_derivation=condition)
            output.append(q)
        for index,label in [(0,'single_first'),(4,'single_last')]:
            q=copy.deepcopy(next(q for q in source if q['scene_id']==seq['scene_id'] and
                                q.get('tags',{}).get('for_fixed_fusion') and q['tags']['frame_index']==index))
            q.update(question_id=f'{vid}__temporal_pilot__{label}',condition=label,max_tokens=48,
                question='What is this person visibly doing? Use short English action phrases. If motion direction cannot be determined from this single image, say unclear.')
            q['tags'].update(pilot=True,pilot_case_kind=kind,for_fixed_fusion=False,
                baseline_note='Single frame378px; montage total756px gives each panel at most252px. Not a matched-per-panel-resolution comparison.')
            output.append(q)
    ontology=Path(source_freeze['ontology_path'])
    validation=validate(output,read(ontology),check_files=True,require_verified=True)
    assert validation['ok'],validation
    manifest=ROOT/'frozen/temporal_pilot.questions.jsonl'
    manifest.write_text(''.join(json.dumps(q,ensure_ascii=False)+'\n' for q in output))
    value=dict(status='frozen',at=time.time(),manifest_path=str(manifest),manifest_sha256=sha(manifest),
        ontology_path=str(ontology),ontology_sha256=sha(ontology),validation=validation,
        configs=CONFIGS,n_clips=5,n_questions_per_config=30,n_expected_answers=210,
        cases=[dict(video_id=v,kind=k,forward_expected=e,split='dev') for v,k,e in CASES],
        source_manifest_sha256=sha(original),generator_sha256=sha(__file__),
        stop_after=True,automatic_analysis=False,automatic_expansion=False,box_deferred=True,
        caveats=['Exploratory feasibility only: five independent source groups, no stable model ranking',
            'All development sources; forward/reverse are paired and do not add independent samples',
            'Reversed panels are a synthetic temporal-order diagnostic, not natural backwards video',
            'Repeated panels are deterministic no-change controls; single frames retain their original visible-action truth',
            'Clothing/posture transitions only; this pilot does not validate repeated eye-rubbing or all continuous actions',
            'Single-frame378px vs montage total756px/252px panels is explicitly different preprocessing',
            'No5-independent-frame action union, no native-video or tracking claim; no inference output used for selection'])
    frozen.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    return value


def execution_audit():
    """Counts only, not accuracy analysis. Used to stop at the approved boundary."""
    matrix=read(ROOT/'results/runtime_matrix.json');pilot=read(ROOT/'frozen/temporal_pilot.freeze.json')
    output={};ready=True
    for phase,configs in [('cue_ablation',[c['id'] for c in matrix['runnable']]),('temporal_pilot',pilot['configs'])]:
        freeze=read(ROOT/f'frozen/{phase}.freeze.json');questions=rows(freeze['manifest_path'])
        expected={(c,q['question_id']) for c in configs for q in questions}
        latest={(r['config_id'],r['question_id']):r for r in rows(ROOT/f'results/{phase}_runs.jsonl')
                if r.get('manifest_sha256')==freeze['manifest_sha256']}
        done={k for k,r in latest.items() if r.get('status') in ('ok','unsupported','oom','failed_after_retry')}
        failures=sum(latest[k].get('status')!='ok' for k in done&expected)
        output[phase]=dict(expected=len(expected),finished=len(done&expected),failures=failures,
            missing=len(expected-done),raw_answers=str(ROOT/f'results/{phase}_runs.jsonl'))
        ready &= not (expected-done)
    return dict(ready_for_user_analysis=bool(ready),at=time.time(),stages=output,
                full_temporal_deferred=True,box_deferred=True,auto_analysis=False,auto_expand=False)


if __name__=='__main__':print(json.dumps(prepare()['validation'],ensure_ascii=False))
