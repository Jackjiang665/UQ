"""Compare frozen E053 response scores and export semantic-span and token diagnostics."""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from common import sha256, write_json

PRIMARY = 'direct__cumulative80__mean'
VAUQ_MATCHED = 'vauq_non_special'

# Fixed by reading questions and answers before opening any score distribution.
ANSWER_TYPES = {
    'entity': ('0073','0127','0273','0275','0192','0104','0017','0201','0487','0139'),
    'text_or_name': ('0554','1378','1465','0662','1287','0609','1350','0963','1439','0734','0728','1115','0950'),
    'number_or_measure': ('0725','1315','1072','1421','0623','1073'),
    'event_or_relation': ('0862',),
}
TYPES = {f'visualcot_{suffix}':name for name, suffixes in ANSWER_TYPES.items() for suffix in suffixes}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def export(path, rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def paired_auc(rows, names, seed=20261128, replicates=2000):
    import numpy as np
    from sklearn.metrics import roc_auc_score
    from evaluation_metrics import auc_precompute

    assert len({r['id'] for r in rows})==len(rows)
    y = np.asarray([not r['correct'] for r in rows],dtype=int)
    positive = np.flatnonzero(y==1)
    negative = np.flatnonzero(y==0)
    result = dict(n=len(rows),correct=len(negative),wrong=len(positive))
    if not len(positive) or not len(negative):
        return dict(**result,status='undefined: single class',metrics={})
    values = np.array([[r[name] for name in names] for r in rows])
    assert np.isfinite(values).all()
    estimates = [auc_precompute(y,column) for column in values.T]
    point = np.asarray([roc_auc_score(y,column) for column in values.T])
    assert np.allclose(point,[f(np.ones(len(rows))) for f in estimates],atol=1e-12)
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(replicates):
        draw = np.concatenate([rng.choice(group,len(group),replace=True) for group in (positive,negative)])
        weight = np.bincount(draw,minlength=len(rows))
        boot.append([f(weight) for f in estimates])
    samples = np.asarray(boot)
    metrics = {name:dict(auroc=float(point[i]),ci95=np.quantile(samples[:,i],[.025,.975]).tolist())
               for i,name in enumerate(names)}
    differences = {}
    for baseline in [b for b in ('vauq',VAUQ_MATCHED,'output_entropy','direct__full_mean') if b in names]:
        first,second = names.index(PRIMARY),names.index(baseline)
        differences[baseline] = dict(delta=float(point[first]-point[second]),
                                     ci95=np.quantile(samples[:,first]-samples[:,second],[.025,.975]).tolist())
    vauq_delta = None
    if VAUQ_MATCHED in names and 'output_entropy' in names:
        first,second = names.index(VAUQ_MATCHED),names.index('output_entropy')
        vauq_delta = dict(delta=float(point[first]-point[second]),
                          ci95=np.quantile(samples[:,first]-samples[:,second],[.025,.975]).tolist())
    return dict(**result,status='defined',metrics=metrics,primary_deltas=differences,vauq_matched_minus_output=vauq_delta)


def supplement(out):
    """Use one first semantic subword per answer to inspect sensitivity to span averaging."""
    stats = read(out/'metrics.json')
    with (out/'tokens.csv').open(encoding='utf-8-sig',newline='') as stream:
        rows = list(csv.DictReader(stream))
    names = [PRIMARY,VAUQ_MATCHED,'output_entropy']
    first_by_question = {}
    for row in rows:
        if row['role']=='semantic_span_token' and row['id'] not in first_by_question:
            first_by_question[row['id']] = dict(id=row['id'],answer_type=row['answer_type'],
                correct=row['response_correct']=='True',**{name:float(row[name]) for name in names})
    assert len(first_by_question)==30
    first = list(first_by_question.values())
    groups = {t:paired_auc([row for row in first if row['answer_type']==t],names) for t in ANSWER_TYPES}
    with (out/'response_scores.csv').open(encoding='utf-8-sig',newline='') as stream:
        responses = [dict(id=row['id'],correct=row['correct']=='True',**{name:float(row[name]) for name in names})
                     for row in csv.DictReader(stream)]
    stats['first_semantic_subword'] = groups
    delta = paired_auc(responses,names)['vauq_matched_minus_output']
    stats['matched_vauq_minus_output'] = delta
    write_json(out/'metrics.json',stats)
    export(out/'first_semantic_subword_auroc.csv',[
        dict(answer_type=t,n=v['n'],correct=v['correct'],wrong=v['wrong'],method=m,
             auroc=v['metrics'][m]['auroc'] if m in v['metrics'] else None,
             status=v['status'],label_type='response label, one first semantic subword per answer')
        for t,v in groups.items() for m in names])
    print(json.dumps(dict(vauq_matched_vs_output=delta,first={t:{m:x['auroc'] for m,x in v['metrics'].items()}
          for t,v in groups.items()})))


def analyze(source, out):
    import numpy as np
    import torch
    from scipy.stats import entropy

    torch.set_num_threads(2)
    result_path = source/'results.json'
    results = read(result_path)
    state = read(source/'status.json')
    plan = read(source/'plan.json')
    assert state['status']=='COMPLETE' and state['results_sha256']==sha256(result_path)
    assert {r['id'] for r in results}==set(TYPES) and len({r['image_sha256'] for r in results})==30
    assert [r['id'] for r in results]==[r['id'] for r in plan['cases']]
    cfg = plan['config']
    candidate_names = [f'{readout}__{option}__{agg}' for readout in cfg['readouts']
                       for option in cfg['selection_strategies'] for agg in cfg['aggregations']]
    span_metrics = [PRIMARY,VAUQ_MATCHED,'output_entropy','direct__full_mean','rmsnorm__cumulative80__mean']
    all_names = ['vauq',VAUQ_MATCHED,'output_entropy',*candidate_names,
                 'direct__full_mean','rmsnorm__full_mean','direct__full_weighted','rmsnorm__full_weighted']
    response_rows,token_rows,span_rows = [],[],[]
    for record in results:
        ident = record['id']
        feature_file = source/'cases'/ident/'features.npz'
        assert sha256(feature_file)==record['features_sha256']
        with np.load(feature_file,allow_pickle=False) as data:
            tokens = record['generation']['tokens']
            keep = data['keep_mask']
            scores = record['scores']
            assert len(tokens)==len(keep)==data['original_logits'].shape[0]
            assert data['generated_ids'].tolist()==record['answer_ids']
            assert np.array_equal(data['full_ids'][0,data['prediction_positions']+1],data['generated_ids'][0])
            # Follow E053's entropy implementation. Also align the VAUQ token domain to E049.
            original, masked = [entropy(torch.from_numpy(data[key]).float().softmax(-1).numpy(),axis=-1,base=2)
                                for key in ('original_logits','masked_logits')]
            per_token_vauq = original-cfg['alpha']*(masked-original)
            assert abs(float(per_token_vauq.mean())-scores['vauq'])<1e-5
            matched = float(per_token_vauq[keep].mean())
            patch_scores = data['token_scores'].reshape(len(candidate_names),len(tokens))
            assert all(abs(float(col[keep].mean())-scores[name])<1e-10 for col,name in zip(patch_scores,candidate_names))
            base = dict(id=ident,source=record['source'],answer_type=TYPES[ident],correct=record['correct_label'],
                        question=record['question'].split('\nNOTE:',1)[0],answer=record['answer'],reference=record['reference'])
            response_rows.append(dict(**base,answer_tokens=int(keep.sum()),**{n:matched if n==VAUQ_MATCHED else scores[n] for n in all_names}))
            # A semantic span is one answer concept, never one observation per subword.
            # Trim standalone leading whitespace. In the one event example isolate its predicate.
            selected = [i for i in np.flatnonzero(keep) if tokens[i].replace('▁','').strip()]
            if ident=='visualcot_0862':
                assert tokens[4:7]==['▁to','wed','▁away']
                selected = [4,5,6]
            span_entries = []
            for i, token in enumerate(tokens):
                if not keep[i]:
                    role = 'special'
                elif not token.replace('▁','').strip():
                    role = 'standalone_space'
                elif i in selected:
                    role = 'semantic_span_token'
                else:
                    role = 'outside_predicate'
                token_score = {name:float(patch_scores[j,i]) for j,name in enumerate(candidate_names)}
                token_score.update({VAUQ_MATCHED:float(per_token_vauq[i]),'output_entropy':float(data['output_entropy'][i]),
                                    'direct__full_mean':scores['direct__full_mean']})
                token_row = dict(**{k:v for k,v in base.items() if k!='correct'},response_correct=base['correct'],
                                 independent_token_correctness=None,token_idx=i,token_id=int(data['generated_ids'][0,i]),
                                 token=token,role=role,used_in_original_response_score=bool(keep[i]),
                                 prediction_position=int(data['prediction_positions'][i]),**token_score)
                token_rows.append(token_row)
                if i in selected:
                    span_entries.append(token_row)
        assert span_entries
        span_rows.append(dict(**base,label_type='response label used as single-span proxy',
                              token_indices='|'.join(str(x) for x in selected),
                              span_tokens=' | '.join(x['token'] for x in span_entries),
                              **{name:float(np.mean([x[name] for x in span_entries])) for name in span_metrics}))
    overall = paired_auc(response_rows,all_names)
    grouped = {t:paired_auc([r for r in span_rows if r['answer_type']==t],span_metrics)
               for t in ANSWER_TYPES}
    stats = dict(response=overall,semantic_span=grouped,seed=20261128,bootstrap_replicates=2000,
                 error_positive=True,primary=PRIMARY,source_results_sha256=sha256(result_path),
                 labels='Unchanged author correctness at response level. Semantic span uses the response label as a proxy only.',
                 true_token_auroc='Unavailable: there are no independent labels for subword tokens.',
                 calls=dict(generation=0,gpu_forward=0,judge=0))
    out.mkdir(exist_ok=False)
    export(out/'response_scores.csv',response_rows)
    export(out/'tokens.csv',token_rows)
    export(out/'semantic_spans.csv',span_rows)
    export(out/'response_auroc.csv',[dict(method=m,auroc=v['auroc'],ci95_low=v['ci95'][0],ci95_high=v['ci95'][1])
                                    for m,v in overall['metrics'].items()])
    group_table = []
    for t,result in grouped.items():
        for m in span_metrics:
            v = result['metrics'].get(m)
            group_table.append(dict(answer_type=t,n=result['n'],correct=result['correct'],wrong=result['wrong'],method=m,
                                auroc=v['auroc'] if v else None,ci95_low=v['ci95'][0] if v else None,
                                ci95_high=v['ci95'][1] if v else None,status=result['status']))
    export(out/'span_auroc.csv',group_table)
    write_json(out/'metrics.json',stats)
    assert not torch.cuda.is_initialized()
    print(json.dumps(dict(overall=overall,spans=grouped,token_rows=len(token_rows)),ensure_ascii=False))


if __name__=='__main__':
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument('source',type=Path)
    arg.add_argument('out',type=Path)
    arg.add_argument('--supplement-only',action='store_true')
    a = arg.parse_args()
    if not a.supplement_only:
        analyze(a.source,a.out)
    supplement(a.out)
