"""E050: audit and analyze existing E049 files; CPU projection of cached h only."""
import argparse,csv,hashlib,itertools,json,os,shutil,sys,time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from common import ROOT,sha256,write_json
DEFAULT_CONFIG = Path(__file__).with_name("config.json")
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def export(p,rows):
    if not rows:p.write_text('',encoding='utf-8');return
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def prepare_case_records(out,src,rows,slots,cfg,plan=None,records=None):
    import numpy as np
    plan=read(src/'plan.json') if plan is None else plan
    records=read(src/'results.json') if records is None else records
    info={c['id']:c for c in plan['cases']}
    selected=sorted({s['id'] for s in slots if s['id']})
    case_records=[]
    for ident in selected:
        r=next(r for r in rows if r['id']==ident);c=info[ident];original=next(x for x in records if x['id']==ident)
        d=out/'cases'/ident;d.mkdir(parents=True)
        for name in ['image.png','model_input.png','geometry.json']:shutil.copy2(src/'inputs'/ident/name,d/name)
        with np.load(src/'cases'/ident/'features.npz',allow_pickle=False) as n:
            ti=int(np.flatnonzero(n['keep_mask'])[0]);a=n['attention_mean'][ti].astype(np.float64);order=np.lexsort((np.arange(576),-a))
            indices=order[:cfg['top_attention_patch_count']];geometry=original['geometry'];patches=[];size=geometry['square_size'];left,top=geometry['padding_offset']
            width,height=geometry['original_size']
            for k,pi in enumerate(indices,1):
                row,col=divmod(int(pi),24);box=[col*14,row*14,(col+1)*14,(row+1)*14]
                raw=[box[0]*size/336-left,box[1]*size/336-top,box[2]*size/336-left,box[3]*size/336-top]
                clipped=[max(0,min(width,raw[0])),max(0,min(height,raw[1])),max(0,min(width,raw[2])),max(0,min(height,raw[3]))]
                patches.append(dict(rank=k,patch_index=int(pi),row=row,col=col,model_box=box,original_box_unclipped=raw,original_box_clipped=clipped,
                    padding_fraction=float(n['padding_fraction'][pi]),raw_attention=float(a[pi]),visual_normalized_attention=float(a[pi]/a.sum()),
                    direct_entropy_cached=float(n['entropies'][0,pi]),rmsnorm_entropy_cached=float(n['entropies'][1,pi])))
            np.savez_compressed(d/'case_features.npz',hidden_selected=n['visual_hidden'][indices],patch_indices=indices,
                attention=a,entropies=n['entropies'],cumulative80_mask=n['selection_masks'][2,ti],prediction_position=n['prediction_positions'][ti],target_id=n['generated_ids'][0,ti],padding_fraction=n['padding_fraction'])
        case=dict(sample=r,selection_reasons=[s for s in slots if s['id']==ident],patches=patches,geometry=geometry,
            prediction_token=original['generation']['tokens'][ti],prediction_position=int(original['prompt_length']-1+ti),
            source_features_sha256=original['features_sha256'],choices=c['choices'])
        write_json(d/'case.json',case);case_records.append(case)
    return case_records

def analyze(out, config_path=DEFAULT_CONFIG):
    os.environ['CUDA_VISIBLE_DEVICES']=''
    import numpy as np
    from scipy.stats import pearsonr,spearmanr,rankdata
    from sklearn.metrics import roc_auc_score
    from evaluation_metrics import auc_precompute
    from visual_entropy import independent_checks
    cfg=read(config_path);src=ROOT/cfg['source_run']
    out.mkdir(parents=True,exist_ok=False)
    shutil.copy2(config_path,out/'config_frozen.json');shutil.copy2(__file__,out/'analysis_source.py.txt')
    binding=dict(frozen_before_case_selection=True,created=time.time(),config_sha256=sha256(config_path),
        source={n:sha256(src/n) for n in ['plan.json','results.json','metrics.json','analysis_manifest.json','inference_manifest.json']})
    write_json(out/'binding.json',binding)
    plan=read(src/'plan.json');records=read(src/'results.json');original_metrics=read(src/'metrics.json')
    assert read(src/'status.json')['status']=='COMPLETE' and len(records)==100
    assert [r['id'] for r in records]==[c['id'] for c in plan['cases']]
    info={c['id']:c for c in plan['cases']};methods=cfg['methods'];verified=[];rows=[];cache_missing=[];max_score_error=0.
    required=['visual_hidden','entropies','attention_by_head','attention_mean','normalized_attention','visual_mass','selection_masks','counts','coverage','order','keep_mask','full_ids','prediction_positions','generated_ids','visual_positions','output_entropy','padding_fraction']
    for r in records:
        ident=r['id'];p=src/'cases'/ident/'features.npz';assert sha256(p)==r['features_sha256']
        with np.load(p,allow_pickle=False) as n:
            missing=[k for k in required if k not in n.files]
            if missing:cache_missing.append(dict(id=ident,missing=missing));continue
            assert n['visual_hidden'].shape==(576,4096) and n['entropies'].shape==(2,576)
            assert n['keep_mask'].sum()==1 and n['keep_mask'][0] and n['generated_ids'].shape==(1,2)
            check=independent_checks(n,r['scores'],plan['config']);max_score_error=max(max_score_error,check['max_score_difference'])
            assert hashlib.sha256(n['visual_hidden'].tobytes()).hexdigest()==r['raw_hidden_sha256']
            assert all(np.isfinite(n[k]).all() for k in ['visual_hidden','entropies','attention_by_head','output_entropy'])
            assert r['causal_checks']['future_max']==r['causal_checks']['visual_to_suffix_max']==0
        for name,digest in [('image.png',r['image_sha256']),('model_input.png',r['model_input_sha256'])]:
            assert sha256(src/'inputs'/ident/name)==digest
        assert type(r['correct_label']) is bool
        c=info[ident]
        row=dict(id=ident,task=r['task'],correct=r['correct_label'],error=int(not r['correct_label']),
            question=c['question'],choices=json.dumps(c['choices'],ensure_ascii=False),question_for_model=c['question_for_model'],
            reference_option=r['reference_option'],reference_answer=c['choices'][ord(r['reference_option'])-65],
            model_option=r['parsed_option'],model_answer=c['choices'][ord(r['parsed_option'])-65],
            generated_text=r['answer'],included_tokens=r['included_tokens'],visual_attention_mass=r['verification']['visual_mass'][0],
            **{m:r['scores'][m] for m in methods})
        assert all(np.isfinite(row[m]) for m in methods)
        rows.append(row);verified.append(ident)
    inventory=dict(status='PASS' if len(rows)==100 and not cache_missing else 'INCOMPLETE',expected=100,common_valid=len(rows),
        valid_ids=verified,missing_per_sample=cache_missing,original_answers_labels_hidden_attention_entropies_scores_available=True,
        missing_items=[dict(item='Top10patchvocabularyandprobabilities',status='not saved in E049',recovery='CPU projection of selected cached raw hidden states with checkpoint head/finalNorm; no backbone required'),
            dict(item='causal attribution or independent visual evidence labels',status='not available',recovery='not inferred or manufactured in this analysis')],
        integrity_checks=dict(raw_hashes_images_tokens_selections_scores='PASS',maximum_score_difference=max_score_error),
        backbone_forwards=0,generation_calls=0,training_calls=0)
    write_json(out/'cache_inventory.json',inventory)
    assert len(rows)==100 and not cache_missing,'Cache incomplete: list missing items before statistical analysis'
    assert sum(r['correct'] for r in rows)==68 and len({r['id'] for r in rows})==100
    # No statistics/case inspection precedes the saved configuration and integrity audit above.
    task_rows=[];metric_rows=[];delta_rows=[];corr_rows=[];correlations={};distributions=[];draws={}
    for gi,group in enumerate(cfg['groups']):
        rr=rows if group=='All' else [r for r in rows if r['task']==group]
        n=len(rr);y=np.array([r['error'] for r in rr]);v=np.array([[r[m] for m in methods] for r in rr])
        task_rows.append(dict(group=group,n=n,correct=int((y==0).sum()),errors=int(y.sum()),accuracy=float((y==0).mean())))
        functions=[auc_precompute(y,v[:,i]) for i in range(len(methods))]
        if len(set(y))==2:
            auc=np.array([f(np.ones(n)) for f in functions]);assert np.allclose(auc,[roc_auc_score(y,v[:,i]) for i in range(len(methods))],atol=1e-12)
            rng=np.random.default_rng(cfg['bootstrap_seed']+gi);classes=[np.flatnonzero(y==j) for j in [0,1]];boots=[];weight=[]
            for _ in range(cfg['bootstrap_replicates']):
                picked=np.concatenate([rng.choice(g,len(g),replace=True) for g in classes]);w=np.bincount(picked,minlength=n)
                weight.append(w);boots.append([f(w) for f in functions])
            b=np.array(boots);ci=np.quantile(b,[.025,.975],axis=0)
            np.savez_compressed(out/f'bootstrap_{group}.npz',ids=np.array([r['id'] for r in rr]),methods=np.array(methods),auroc=b,resample_weights=np.array(weight))
            for i,m in enumerate(methods):
                metric_rows.append(dict(group=group,n=n,correct=int((y==0).sum()),errors=int(y.sum()),method=m,auroc=float(auc[i]),ci95_low=float(ci[0,i]),ci95_high=float(ci[1,i]),status='defined'))
                if group=='All':assert abs(auc[i]-original_metrics['methods'][m]['auroc'])<1e-12
            for readout in cfg['readouts']:
                i=methods.index(readout+'__cumulative80__mean')
                for base in [readout+'__full_mean','output_entropy']:
                    j=methods.index(base);dc=np.quantile(b[:,i]-b[:,j],[.025,.975])
                    delta_rows.append(dict(group=group,n=n,method=methods[i],baseline=base,delta=float(auc[i]-auc[j]),ci95_low=float(dc[0]),ci95_high=float(dc[1])))
        else:
            for m in methods:metric_rows.append(dict(group=group,n=n,correct=int((y==0).sum()),errors=int(y.sum()),method=m,auroc=None,ci95_low=None,ci95_high=None,status='undefined: single correctness class'))
        correlations[group]={}
        for kind,func in [('Pearson',pearsonr),('Spearman',spearmanr)]:
            matrix=np.eye(len(methods))
            for i,j in itertools.combinations(range(len(methods)),2):
                const=np.ptp(v[:,i])==0 or np.ptp(v[:,j])==0
                value=None if const else float(func(v[:,i],v[:,j])[0]);matrix[i,j]=matrix[j,i]=np.nan if value is None else value
                corr_rows.append(dict(group=group,n=n,kind=kind,method_a=methods[i],method_b=methods[j],correlation=value,status='constant input' if const else 'defined'))
            correlations[group][kind]=matrix.tolist()
        for error in [0,1]:
            for i,m in enumerate(methods):
                x=v[y==error,i]
                distributions.append(dict(group=group,correct=not bool(error),method=m,n=len(x),mean=float(x.mean()) if len(x) else None,
                    median=float(np.median(x)) if len(x) else None,q25=float(np.quantile(x,.25)) if len(x) else None,q75=float(np.quantile(x,.75)) if len(x) else None,
                    minimum=float(x.min()) if len(x) else None,maximum=float(x.max()) if len(x) else None))
    slots=[]
    for task in ['Count','Relation']:
        rr=[r for r in rows if r['task']==task];n=len(rr)
        for readout in cfg['readouts']:
            full=readout+'__full_mean';region=readout+'__cumulative80__mean'
            ranks={m:(rankdata([r[m] for r in rr],method='average')-.5)/n for m in [full,region]}
            thresholds={m:np.quantile([r[m] for r in rr],[.25,.75]).tolist() for m in [full,region]}
            for j,r in enumerate(rr):
                for m in [full,region]:
                    r[m+'__task_percentile']=float(ranks[m][j]);r[m+'__q25']=thresholds[m][0];r[m+'__q75']=thresholds[m][1]
                    r[m+'__low_wrong']=bool(r['error'] and r[m]<=thresholds[m][0]);r[m+'__high_correct']=bool(r['correct'] and r[m]>=thresholds[m][1])
                r[readout+'__rank_gap']=float(abs(ranks[full][j]-ranks[region][j]))
            choices={
                'low_full_entropy_wrong':sorted([r for r in rr if r[full+'__low_wrong']],key=lambda r:(r[full],r['id'])),
                'high_full_entropy_correct':sorted([r for r in rr if r[full+'__high_correct']],key=lambda r:(-r[full],r['id'])),
                'full_region_rank_disagreement':sorted(rr,key=lambda r:(-r[readout+'__rank_gap'],r['id']))}
            for kind,candidates in choices.items():
                r=candidates[0] if candidates else None
                slots.append(dict(task=task,readout=readout,criterion=kind,eligible=len(candidates),id=None if r is None else r['id'],
                    full_q25=thresholds[full][0],full_q75=thresholds[full][1],
                    full_entropy=None if r is None else r[full],region_entropy=None if r is None else r[region],
                    full_percentile=None if r is None else r[full+'__task_percentile'],region_percentile=None if r is None else r[region+'__task_percentile'],
                    rank_gap=None if r is None else r[readout+'__rank_gap'],status='selected' if r else 'no eligible sample; threshold not relaxed'))
    selected=sorted({s['id'] for s in slots if s['id']})
    case_records=prepare_case_records(out,src,rows,slots,cfg,plan,records)
    export(out/'sample_scores_and_flags.csv',rows);write_json(out/'sample_scores_and_flags.json',rows)
    export(out/'task_statistics.csv',task_rows);export(out/'task_auroc.csv',metric_rows);export(out/'paired_auroc_deltas.csv',delta_rows)
    export(out/'correlations.csv',corr_rows);write_json(out/'correlation_matrices.json',dict(methods=methods,groups=correlations))
    export(out/'score_distribution_summary.csv',distributions);export(out/'case_selection_slots.csv',slots)
    write_json(out/'case_selection.json',dict(rules=cfg['case_selection'],slots=slots,unique_ids=selected))
    write_json(out/'cases.json',case_records)
    summary=dict(status='STATISTICS_COMPLETE',common_valid=100,tasks=task_rows,auroc=metric_rows,paired_deltas=delta_rows,
        unique_cases=len(selected),selected_ids=selected,empty_slots=[s for s in slots if s['id'] is None],missing_cache_items=inventory['missing_items'],
        max_score_error=max_score_error,source_aggregate_auroc_reproduced=True,generation_calls=0,backbone_forwards=0,training_calls=0)
    write_json(out/'summary.json',summary);print(json.dumps(summary,indent=2),flush=True)

def decode_cases(out,reuse_existing=False,model_path=None):
    os.environ.update(CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    shutil.copy2(__file__,out/'decode_source.py.txt')
    import numpy as np,torch
    from safetensors import safe_open
    from transformers import AutoConfig
    from transformers.models.llama.modeling_llama import LlamaRMSNorm
    from aligned_llava import load_processor
    from visual_entropy import decode
    from types import SimpleNamespace
    cfg=read(out/'config_frozen.json');src=ROOT/cfg['source_run'];plan=read(src/'plan.json');md=Path(model_path or plan['config']['model_path'])
    torch.set_num_threads(cfg['cpu_threads'])
    index=read(md/'model.safetensors.index.json')['weight_map'];binding=read(src/'runtime_binding.json');keys={}
    for kind,end in [('head','lm_head.weight'),('norm','model.norm.weight')]:
        hits=[k for k in index if k.endswith(end)];assert len(hits)==1;keys[kind]=hits[0]
    for file in {index[k] for k in keys.values()}:assert sha256(md/file)==binding['model_file_sha256'][file]
    head=torch.nn.Linear(4096,32064,bias=False,device='meta',dtype=torch.float32).to_empty(device='cpu')
    norm=LlamaRMSNorm(4096,eps=AutoConfig.from_pretrained(str(md),local_files_only=True).text_config.rms_norm_eps).to(dtype=torch.float32)
    for kind,module in [('head',head),('norm',norm)]:
        with safe_open(str(md/index[keys[kind]]),framework='pt',device='cpu') as f:module.weight.data.copy_(f.get_tensor(keys[kind]).float())
    head.eval();norm.eval();tokenizer=load_processor(str(md)).tokenizer
    stub=SimpleNamespace(device=torch.device('cpu'),dtype=torch.float32,lm_head=head,model=SimpleNamespace(language_model=SimpleNamespace(norm=norm)))
    rows=[];max_delta=0.;calls={'count':0,'rows':0};reused_cases=0
    def count(module,args,output):calls['count']+=1;calls['rows']+=len(args[0])
    handle=norm.register_forward_hook(count)
    try:
        with torch.inference_mode():
            for case in read(out/'cases.json'):
                ident=case['sample']['id'];d=out/'cases'/ident
                with np.load(d/'case_features.npz',allow_pickle=False) as n:hidden=torch.from_numpy(n['hidden_selected'].copy())
                cached=read(d/'top10_decode.json') if reuse_existing and (d/'top10_decode.json').exists() else None
                if cached is not None:reused_cases+=1
                decoded={};norm_checks={}
                for readout in cfg['readouts']:
                    if cached is None:
                        before=dict(calls);result=decode(stub,tokenizer,hidden,apply_norm=readout=='rmsnorm')
                        norm_checks[readout]=dict(calls=calls['count']-before['count'],rows=calls['rows']-before['rows'])
                    else:
                        result=cached['decoded'][readout];norm_checks[readout]=cached['norm_checks'][readout]
                        assert [x['patch_index'] for x in result]==[p['patch_index'] for p in case['patches']]
                    assert norm_checks[readout]['rows']==(8 if readout=='rmsnorm' else 0)
                    for patch,item in zip(case['patches'],result):
                        original=patch[readout+'_entropy_cached'];delta=item['entropy_nats']-original;max_delta=max(max_delta,abs(delta))
                        item.update(patch_index=patch['patch_index'],entropy_cached=original,cpu_fp32_entropy_delta=delta)
                        for rank,token in enumerate(item['top10'],1):rows.append(dict(id=ident,attention_rank=patch['rank'],patch_index=patch['patch_index'],row=patch['row'],col=patch['col'],readout=readout,word_rank=rank,
                            token_id=token['id'],token=token['token'],text=token['text'],probability=token['probability'],
                            entropy_cached=original,entropy_cpu_fp32=item['entropy_nats'],cpu_fp32_entropy_delta=delta))
                    decoded[readout]=result
                write_json(d/'top10_decode.json',dict(dtype='CPU FP32 supplemental; original stats use cached GPU FP16 readout',decoded=decoded,norm_checks=norm_checks))
    finally:handle.remove()
    export(out/'patch_top10.csv',rows)
    manifest=dict(status='PASS',unique_cases=len(read(out/'cases.json')),patches_per_case=8,rows=len(rows),
        reused_cases=reused_cases,newly_projected_cases=len(read(out/'cases.json'))-reused_cases,
        precision='CPU FP32 only; same original head and finalNorm weights; supplemental qualitative readout, not exact original FP16 probability reproduction',
        max_abs_entropy_deviation_from_original=max_delta,cuda_initialized=torch.cuda.is_initialized(),
        generation_calls=0,backbone_forwards=0,model_instantiated=False,checkpoint_weight_files={n:sha256(md/n) for n in {index[k] for k in keys.values()}})
    assert not manifest['cuda_initialized'];write_json(out/'decode_manifest.json',manifest);print(json.dumps(manifest,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mode',choices=['analyze','decode'],required=True);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    p.add_argument('--model-path', type=Path)
    a=p.parse_args()
    if a.mode=='analyze':
        analyze(a.output_dir,a.config)
    else:
        decode_cases(a.output_dir,model_path=a.model_path)
