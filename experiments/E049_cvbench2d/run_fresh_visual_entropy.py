"""E049 fresh CV2D generation; reuse existing readout, selection and AUROC code.

prepare reads public data only; run generates and freezes all raw results before
analyze computes metrics. Old generated answers/correctness labels are never read.
"""
import argparse
import csv
import hashlib
import html
import json
import os
import shutil
import socket
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from common import ROOT,read,sha256,write_json
from cvbench import canonical_option
from visual_entropy import aggregate,array_sha,decode,independent_checks,methods,padded_input,select

DEFAULT_CONFIG = Path(__file__).with_name("config.json")
def export(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def prepare(out, config_path=DEFAULT_CONFIG):
    from collections import Counter
    cfg=read(config_path);asset=ROOT/cfg['data_assets'];data=read(asset/'data_manifest.json')
    assert data['revision']==cfg['dataset_revision']
    pool=[r for r in data['rows'] if r['type']=='2D']
    assert len(pool)==1438 and len({r['image_sha256'] for r in pool})==1438
    chosen=sorted(pool,key=lambda r:hashlib.sha256((cfg['selection_key']+'|'+r['id']).encode()).hexdigest())[:cfg['sample_count']]
    out.mkdir(parents=True,exist_ok=False);cases=[]
    for r in chosen:
        p=out/'inputs'/r['id'];p.mkdir(parents=True)
        src=asset/r['image_path'];assert sha256(src)==r['image_sha256'];shutil.copy2(src,p/'image.png')
        cases.append({k:r[k] for k in ['id','idx','task','source','image_sha256','image_size','question','choices','answer','question_for_model']})
    plan=dict(config=cfg,config_sha256=sha256(config_path),created=time.time(),cases=cases,
        dataset_manifest_sha256=sha256(asset/'data_manifest.json'),public_pool=1438,
        task_counts=dict(Counter(c['task'] for c in cases)),selection_uses_model_answers_or_labels=False,
        old_answer_cache_loaded=False,old_author_labels_loaded=False)
    write_json(out/'plan.json',plan);write_json(out/'status.json',dict(status='PREPARED',completed=0,expected=100))
    print(json.dumps({'status':'PREPARED','samples':len(cases),'tasks':plan['task_counts'],'plan_sha256':sha256(out/'plan.json')}),flush=True)



def run(out, config_path=DEFAULT_CONFIG):
    from gpu import gpu_snapshot
    plan=read(out/'plan.json');cfg=plan['config']
    assert read(out/'status.json')['status']=='PREPARED'
    assert sha256(config_path)==plan['config_sha256']
    old=read(ROOT/cfg['model_hash_reference'])
    model_hashes=old['model_file_sha256'] # Weights only: no old answers/labels are accessed.
    for name,digest in model_hashes.items():assert sha256(Path(cfg['model_path'])/name)==digest,name
    source_files=[ROOT/'src'/name for name in ('aligned_llava.py','aligned_qwen.py','common.py','cvbench.py','evaluation_metrics.py','gpu.py','visual_entropy.py')]
    source_files.append(Path(__file__).resolve())
    hashes={p.relative_to(ROOT).as_posix():sha256(p) for p in source_files}
    shutil.copy2(__file__,out/'inference_source.py.txt')
    write_json(out/'runtime_binding.json',dict(plan_sha256=sha256(out/'plan.json'),model_file_sha256=model_hashes,reused_code_sha256=hashes))
    state=dict(status='GPU_PREFLIGHT',pid=os.getpid(),host=socket.gethostname(),started=time.time(),completed=0,
        generation_calls=0,replay_calls=0,generation_forward_calls=0,masked_forward_calls=0,judge_calls=0,old_answer_cache_loaded=False)
    def update(status,**kw):
        state.update(status=status,updated=time.time(),**kw);write_json(out/'status.json',state);print(json.dumps(state),flush=True)
    snapshots=[]
    for i in range(cfg['idle_samples']):
        snapshots.append(gpu_snapshot(cfg['gpu_index'],cfg))
        if not snapshots[-1]['available']:break
        if i+1<cfg['idle_samples']:time.sleep(1)
    write_json(out/'gpu_preflight.json',snapshots)
    if len(snapshots)!=cfg['idle_samples'] or not all(s['available'] for s in snapshots):
        update('WAITING_FOR_FREE_GPU');return
    os.environ.update(CUDA_VISIBLE_DEVICES=snapshots[-1]['gpu_uuid'],HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
        CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    import numpy as np
    import torch
    from PIL import Image
    from aligned_llava import AlignedLlava
    torch.set_num_threads(cfg['cpu_threads']);torch.manual_seed(cfg['seed']);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.cuda.set_per_process_memory_fraction(cfg['memory_fraction'],0)
    records=[];smoke=[]
    try:
        update('LOADING_MODEL');adapter=AlignedLlava(dict(cfg,layer_start=24,layer_end=25));model=adapter.model
        def forbidden(*a,**kw):raise AssertionError('Masking forbidden in E049')
        adapter.controlled_forward=forbidden
        def count_forward(module,args):state['generation_forward_calls']+=1
        with torch.inference_mode():
            for ci,case in enumerate(plan['cases']):
                ident=case['id'];folder=out/'inputs'/ident;started=time.time()
                assert sha256(folder/'image.png')==case['image_sha256']
                live=gpu_snapshot(cfg['gpu_index'],cfg)
                assert not [p for p in live['processes'] if int(p[1])!=os.getpid()],'Another compute process appeared'
                image=Image.open(folder/'image.png').convert('RGB');square,geometry=padded_input(image,adapter.processor)
                inputs=adapter._prepare_inputs(square,case['question_for_model'])
                pixels=inputs.pixel_values.cpu().numpy();pixel_sha=array_sha(pixels)
                restored=pixels[0].transpose(1,2,0)*np.array(adapter.processor.image_processor.image_std)+np.array(adapter.processor.image_processor.image_mean)
                Image.fromarray(np.clip(np.rint(restored*255),0,255).astype(np.uint8)).save(folder/'model_input.png')
                square.save(folder/'padded_image.png');write_json(folder/'geometry.json',geometry)
                prompt=inputs.input_ids.shape[1]
                update('GENERATING',current_id=ident,generation_calls=state['generation_calls']+1)
                handle=model.register_forward_pre_hook(count_forward)
                try:
                    generated=model.generate(**inputs,do_sample=False,num_beams=1,max_new_tokens=cfg['max_new_tokens'],
                        use_cache=True,return_dict_in_generate=True,output_scores=True,repetition_penalty=1.0,
                        pad_token_id=adapter.tokenizer.pad_token_id)
                finally:handle.remove()
                assert torch.equal(generated.sequences[:,:prompt],inputs.input_ids)
                ids=generated.sequences[:,prompt:];assert ids.shape[1]>0
                gen_logits=torch.stack(generated.scores).squeeze(1).float().cpu()
                assert len(gen_logits)==ids.shape[1]
                assert torch.equal(gen_logits.argmax(-1),ids[0].cpu()),'Greedy outputs must equal generation argmax'
                answer=adapter.processor.decode(ids[0],skip_special_tokens=True,clean_up_tokenization_spaces=False)
                parsed=canonical_option(answer,len(case['choices']));gold=canonical_option(case['answer'],len(case['choices']));assert gold
                correct=bool(parsed is not None and parsed==gold)
                keep=np.array([int(v) not in adapter.tokenizer.all_special_ids for v in ids[0]],dtype=bool);assert keep.any()
                adapter.generation=dict(prompt_ids=inputs.input_ids.cpu().tolist(),pixel_values_sha256=pixel_sha,
                    raw_ids=ids.cpu().tolist(),scored_ids=ids.cpu().tolist(),tokens=adapter.tokenizer.convert_ids_to_tokens(ids[0].tolist()))
                full=torch.cat([inputs.input_ids,ids],-1);s=full.shape[1];vision=(full[0]==model.config.image_token_index).nonzero(as_tuple=True)[0]
                assert len(vision)==576 and int(vision[-1])<prompt-1
                queries=torch.arange(prompt-1,prompt+ids.shape[1]-1,device=adapter.device)
                assert torch.equal(full[0,queries+1],ids[0]);captured={}
                def hidden_hook(module,args,output):
                    h=output[0] if isinstance(output,tuple) else output
                    captured['h']=h[0].index_select(0,vision).detach().cpu().clone()
                def attention_hook(module,args,output):
                    weights=output[1];assert weights.shape==(1,32,s,s)
                    rows=weights[0].index_select(1,queries)
                    future=max(float(rows[:,j,int(q)+1:].abs().max()) for j,q in enumerate(queries))
                    suffix=float(weights[0,:,vision[0]:vision[-1]+1,vision[-1]+1:].abs().max())
                    row_error=float((rows.float().sum(-1)-1).abs().max())
                    assert future==0 and suffix==0 and row_error<.002
                    captured['heads']=rows.index_select(-1,vision).detach().cpu().clone()
                    captured['causal']=dict(future_max=future,visual_to_suffix_max=suffix,row_sum_max_error=row_error)
                block=model.model.language_model.layers[24]
                hooks=[block.register_forward_hook(hidden_hook),block.self_attn.register_forward_hook(attention_hook)]
                try:logits=adapter.get_logits(square,case['question_for_model'],ids)
                finally:
                    for hook in hooks:hook.remove()
                state['replay_calls']+=1
                assert adapter.context['original_evidence']['position_assertions']==32
                logp=logits.float().log_softmax(-1);gen_logp=gen_logits.log_softmax(-1)
                kl=(gen_logp.exp()*(gen_logp-logp)).sum(-1)
                assert float(kl.max())<cfg['max_generation_replay_kl'],'Generation/replay distribution drift exceeds frozen tolerance'
                output_h=(-(logp.exp()*logp).sum(-1)).numpy().astype(np.float64)
                h=captured['h'];hsha=array_sha(h.numpy());readouts=[];norm_checks={}
                counter={'rows':0,'calls':0}
                def norm_hook(module,args,output):counter['rows']+=len(args[0]);counter['calls']+=1
                norm_handle=model.model.language_model.norm.register_forward_hook(norm_hook)
                try:
                    for readout in cfg['readouts']:
                        before=dict(counter);d=decode(model,adapter.tokenizer,h,apply_norm=readout=='rmsnorm')
                        readouts.append(np.array([x['entropy_nats'] for x in d],dtype=np.float32))
                        rows=counter['rows']-before['rows'];calls=counter['calls']-before['calls']
                        assert rows==(576 if readout=='rmsnorm' else 0)
                        norm_checks[readout]=dict(rows=rows,calls=calls,per_patch=1 if rows else 0)
                finally:norm_handle.remove()
                assert hsha==array_sha(h.numpy())
                heads=captured['heads'].numpy();attention=captured['heads'].float().mean(0).numpy()
                w,mass,masks,counts,coverage,order=select(attention,cfg)
                entropies=np.stack(readouts);scores={};token_scores=[]
                for ri,readout in enumerate(cfg['readouts']):
                    vals,token=aggregate(entropies[ri],w,masks,keep,cfg);token_scores.append(token)
                    scores.update({readout+'__'+key:value for key,value in vals.items()})
                    scores[readout+'__full_mean']=float(entropies[ri].astype(np.float64).mean())
                    scores[readout+'__full_weighted']=float((w@entropies[ri].astype(np.float64))[keep].mean())
                scores['output_entropy']=float(output_h[keep].mean())
                n=dict(visual_hidden=h.numpy(),entropies=entropies,attention_by_head=heads,attention_mean=attention,
                    normalized_attention=w,visual_mass=mass,selection_masks=masks,counts=counts,coverage=coverage,
                    order=order,token_scores=np.stack(token_scores),keep_mask=keep,generated_ids=ids.cpu().numpy(),
                    prompt_length=np.array(prompt),full_ids=full.cpu().numpy(),prediction_positions=queries.cpu().numpy(),
                    visual_positions=vision.cpu().numpy(),output_entropy=output_h,generation_logits=gen_logits.numpy(),
                    replay_logits=logits.numpy(),padding_fraction=np.array(geometry['padding_fraction']))
                verified=independent_checks(n,scores,cfg)
                entropy_errors=[]
                if ci<2:
                    for ri,readout in enumerate(cfg['readouts']):
                        hv=h[:32].to(device=model.device,dtype=model.dtype)
                        if readout=='rmsnorm':hv=model.model.language_model.norm(hv)
                        z=model.lm_head(hv).double().cpu();lp=z.log_softmax(-1)
                        reference=(-(lp.exp()*lp).sum(-1)).numpy()
                        e=float(np.abs(reference-entropies[ri,:32]).max());assert e<3e-5
                        entropy_errors.append(e)
                    smoke.append(dict(id=ident,**verified,norm_checks=norm_checks,full_vocab_f64_entropy_errors=entropy_errors,
                        generation_replay_max_kl=float(kl.max()),causal=captured['causal']))
                dest=out/'cases'/ident;dest.mkdir(parents=True)
                np.savez_compressed(dest/'features.npz',**n)
                record=dict(id=ident,task=case['task'],question=case['question_for_model'],reference=case['answer'],answer=answer,
                    parsed_option=parsed,reference_option=gold,correct_label=correct,parse_failed=parsed is None,
                    label_source='fresh answer exact-option comparison to public dataset gold',image_sha256=case['image_sha256'],
                    generation=adapter.generation,generation_terminated_with_eos=int(ids[0,-1])==adapter.tokenizer.eos_token_id,
                    hit_max_new_tokens=ids.shape[1]==cfg['max_new_tokens'],prompt_length=prompt,answer_tokens=ids.shape[1],included_tokens=int(keep.sum()),
                    scores=scores,norm_checks=norm_checks,raw_hidden_sha256=hsha,causal_checks=captured['causal'],
                    generation_replay_max_kl=float(kl.max()),generation_replay_max_logit_delta=float((gen_logits-logits).abs().max()),
                    replay_top1_matches_generated=int((logits.argmax(-1)==ids[0].cpu()).sum()),
                    verification=verified,features_sha256=sha256(dest/'features.npz'),model_input_sha256=sha256(folder/'model_input.png'),
                    geometry=geometry,seconds=time.time()-started)
                write_json(dest/'record.json',record);records.append(record)
                update('SMOKE2_PASS' if ci==1 else 'RUNNING',completed=len(records),current_id=ident)
                if ci==1:write_json(out/'smoke2.json',dict(status='PASS',checks=smoke))
                del generated,inputs,full,ids,logits,gen_logits,h,heads,captured,n
        write_json(out/'results.json',records)
        write_json(out/'inference_manifest.json',dict(status='PASS',cases=100,plan_sha256=sha256(out/'plan.json'),
            results_sha256=sha256(out/'results.json'),script_sha256=sha256(out/'inference_source.py.txt'),
            generation_calls=state['generation_calls'],generation_forward_calls=state['generation_forward_calls'],replay_calls=state['replay_calls'],
            masked_forward_calls=0,judge_calls=0,old_answer_cache_loaded=False,old_author_labels_loaded=False,
            elapsed_seconds=time.time()-state['started'],peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3))
        update('INFERENCE_COMPLETE',completed=100)
    except Exception as exc:
        update('FAILED',error=repr(exc));raise

def analyze(out):
    os.environ['CUDA_VISIBLE_DEVICES']=''
    import numpy as np
    from sklearn.metrics import roc_auc_score
    from evaluation_metrics import auc_precompute,self_check,stats
    assert self_check()['status']=='PASS'
    plan=read(out/'plan.json');cfg=plan['config'];inf=read(out/'inference_manifest.json');assert inf['status']=='PASS'
    assert inf['results_sha256']==sha256(out/'results.json') and inf['plan_sha256']==sha256(out/'plan.json')
    records=read(out/'results.json');assert len(records)==100 and [r['id'] for r in records]==[c['id'] for c in plan['cases']]
    assert read(out/'smoke2.json')['status']=='PASS'
    names=[m[3] for m in methods(cfg)]+cfg['baselines'];counts={s:[] for s in cfg['selection_strategies']}
    token_rows=[];response_rows=[];selection_rows=[];patch_rows=[];selections=[];visual_mass=[];max_error=0.
    for c,r in zip(plan['cases'],records):
        f=out/'cases'/r['id']/'features.npz';assert sha256(f)==r['features_sha256']
        assert r['parsed_option']==canonical_option(r['answer'],len(c['choices']))
        assert r['reference_option']==canonical_option(c['answer'],len(c['choices']))
        assert r['correct_label'] is (r['parsed_option'] is not None and r['parsed_option']==r['reference_option'])
        with np.load(f,allow_pickle=False) as n:
            checks=independent_checks(n,r['scores'],cfg);max_error=max(max_error,checks['max_score_difference'])
            keep=n['keep_mask'];visual_mass.extend(n['visual_mass'][keep].tolist())
            assert array_sha(n['visual_hidden'])==r['raw_hidden_sha256']
            for si,s in enumerate(cfg['selection_strategies']):
                counts[s].extend(n['counts'][si,keep].tolist())
                for ti in range(len(keep)):
                    chosen=n['order'][ti,:n['counts'][si,ti]]
                    selection_rows.append(dict(id=r['id'],generation_index=ti,included=bool(keep[ti]),token=r['generation']['tokens'][ti],
                        strategy=s,count=int(n['counts'][si,ti]),visual_mass=float(n['visual_mass'][ti]),
                        selected_visual_mass=float(n['coverage'][si,ti]),selected_padding_fraction_mean=float(n['padding_fraction'][chosen].mean())))
                    selections.append(dict(id=r['id'],generation_index=ti,included=bool(keep[ti]),strategy=s,indices=chosen.tolist()))
                    for ri,readout in enumerate(cfg['readouts']):
                        for ai,aggregation in enumerate(cfg['aggregations']):
                            token_rows.append(dict(id=r['id'],generation_index=ti,included=bool(keep[ti]),token=r['generation']['tokens'][ti],
                                prediction_position=int(n['prediction_positions'][ti]),readout=readout,strategy=s,aggregation=aggregation,
                                score=float(n['token_scores'][ri,si,ai,ti])))
            for pi in range(576):patch_rows.append(dict(id=r['id'],patch_index=pi,row=pi//24,col=pi%24,
                direct_entropy=float(n['entropies'][0,pi]),rmsnorm_entropy=float(n['entropies'][1,pi]),padding_fraction=float(n['padding_fraction'][pi])))
        response_rows.append(dict(id=r['id'],task=r['task'],answer=r['answer'],reference=r['reference'],parsed=r['parsed_option'],
            correct_label=r['correct_label'],error=int(not r['correct_label']),parse_failed=r['parse_failed'],included_tokens=r['included_tokens'],**r['scores']))
    y=np.array([r['error'] for r in response_rows]);values=np.array([[r[n] for n in names] for r in response_rows])
    assert len({r['image_sha256'] for r in records})==100 and np.isfinite(values).all()
    assert len(set(y))==2,'AUROC undefined with only one class; preserve all completed results without retuning'
    funcs=[auc_precompute(y,values[:,i]) for i in range(len(names))];point=np.array([f(np.ones(100)) for f in funcs])
    assert np.allclose(point,[roc_auc_score(y,values[:,i]) for i in range(len(names))],atol=1e-12,rtol=0)
    rng=np.random.default_rng(cfg['bootstrap_seed']);groups=[np.flatnonzero(y==k) for k in [0,1]];b=[];weights=[]
    for _ in range(cfg['bootstrap_replicates']):
        chosen=np.concatenate([rng.choice(g,size=len(g),replace=True) for g in groups]);w=np.bincount(chosen,minlength=100)
        weights.append(w);b.append([f(w) for f in funcs])
    b=np.array(b);ci=np.quantile(b,[.025,.975],axis=0);index={n:i for i,n in enumerate(names)}
    metrics={n:dict(auroc=float(point[i]),ci95=ci[:,i].tolist()) for i,n in enumerate(names)}
    comparisons=[]
    for readout,s,ag,key in methods(cfg):
        base=readout+'__full_'+('mean' if ag=='mean' else 'weighted');i,j=index[key],index[base]
        delta_ci=np.quantile(b[:,i]-b[:,j],[.025,.975]);avg=index[readout+'__full_mean']
        avg_ci=np.quantile(b[:,i]-b[:,avg],[.025,.975])
        comparisons.append(dict(method=key,readout=readout,strategy=s,aggregation=ag,auroc=float(point[i]),
            ci95_lower=float(ci[0,i]),ci95_upper=float(ci[1,i]),matched_baseline=base,baseline_auroc=float(point[j]),
            delta_vs_matched=float(point[i]-point[j]),delta_ci95_lower=float(delta_ci[0]),delta_ci95_upper=float(delta_ci[1]),
            delta_vs_readout_full_mean=float(point[i]-point[avg]),full_mean_delta_ci95_lower=float(avg_ci[0]),full_mean_delta_ci95_upper=float(avg_ci[1]),
            mean_patch_count=float(np.mean(counts[s]))))
    result=dict(experiment='E049',samples=100,correct=int((y==0).sum()),errors=int(y.sum()),
        parse_failures=sum(r['parse_failed'] for r in records),max_length_hits=sum(r['hit_max_new_tokens'] for r in records),
        task_counts=plan['task_counts'],methods=metrics,candidates=comparisons,selection_stats={s:stats(v) for s,v in counts.items()},
        visual_mass_stats=stats(visual_mass),included_tokens=sum(r['included_tokens'] for r in records),
        fresh_generation=True,old_answers_or_labels_reused=False,preprocessing='square mean-color pad preserving entire image; all576eligible',
        layer_index=24,decoder_block_ordinal=25,bootstrap_replicates=len(b),bootstrap_seed=cfg['bootstrap_seed'],
        bootstrap_unit='paired unique images, stratified by observed correctness',intervals='exploratory95percentile, unadjusted',
        plan_sha256=sha256(out/'plan.json'),verification=dict(status='PASS',all100_independent_checks=True,
        max_score_difference=max_error,raw_hidden_shared=True,direct_norm_per_patch=0,rmsnorm_per_patch=1),
        generation_calls=inf['generation_calls'],replay_calls=inf['replay_calls'],judge_calls=0,
        max_generation_replay_kl=max(r['generation_replay_max_kl'] for r in records))
    write_json(out/'metrics.json',result);export(out/'comparison12.csv',comparisons)
    export(out/'baseline_comparison.csv',[dict(method=n,auroc=metrics[n]['auroc'],ci95_lower=metrics[n]['ci95'][0],ci95_upper=metrics[n]['ci95'][1]) for n in cfg['baselines']])
    export(out/'response_scores.csv',response_rows);export(out/'token_scores.csv',token_rows);export(out/'token_selections.csv',selection_rows)
    export(out/'patch_entropies.csv',patch_rows);export(out/'selection_statistics.csv',[dict(strategy=s,**stats(v)) for s,v in counts.items()])
    (out/'selected_patch_indices.jsonl').write_text('\n'.join(json.dumps(r) for r in selections)+'\n',encoding='utf-8')
    np.savez_compressed(out/'bootstrap.npz',method_names=np.array(names),auroc=b,resample_weights=np.array(weights))
    write_json(out/'verification.json',result['verification'])
    artifacts=['metrics.json','comparison12.csv','baseline_comparison.csv','response_scores.csv','token_scores.csv','token_selections.csv','patch_entropies.csv','selection_statistics.csv','selected_patch_indices.jsonl','bootstrap.npz','verification.json']
    write_json(out/'analysis_manifest.json',dict(script_sha256=sha256(__file__),artifacts={p:sha256(out/p) for p in artifacts}))
    state=read(out/'status.json');state.update(status='COMPLETE',all12_evaluated=True,verified=True);write_json(out/'status.json',state)
    print(json.dumps(result,indent=2),flush=True)

def render(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from plotting import configure_fonts
    configure_fonts(plt,font_manager)
    m=read(out/'metrics.json');rn={'direct':'直接 LM Head','rmsnorm':'最终 RMSNorm + LM Head'}
    sn={'top8':'Top-8','cumulative50':'累计50%','cumulative80':'累计80%'};an={'mean':'均值','weighted':'加权'}
    fig=plt.figure(figsize=(18,13),facecolor='white')
    fig.text(.04,.95,'CV-Bench 2D：全新生成回答的视觉熵实验',fontsize=25,weight='bold')
    fig.text(.04,.912,f"LLaVA-1.5-7B · 100题：正确{m['correct']}，错误{m['errors']} · 第25块 / index24 · 完整图像补边 · 无旧回答或旧标签",fontsize=13)
    fig.text(.04,.875,f"严格选项判分；格式失败{m['parse_failures']}条。输出预测熵 AUROC {100*m['methods']['output_entropy']['auroc']:.2f}% 。所有分数越大表示风险越高。",fontsize=12)
    base=[]
    for readout in ['direct','rmsnorm']:
        row=[rn[readout]]
        for ag in ['mean','weighted']:
            x=m['methods'][readout+'__full_'+ag];row.append(f"{100*x['auroc']:.2f}% [{100*x['ci95'][0]:.2f}, {100*x['ci95'][1]:.2f}]")
        base.append(row)
    ax=fig.add_axes([.04,.72,.92,.12]);ax.axis('off')
    tab=ax.table(cellText=base,colLabels=['读出','全图均值 AUROC [95%区间]','全图加权 AUROC [95%区间]'],cellLoc='center',bbox=[0,0,1,1],colWidths=[.28,.36,.36])
    tab.auto_set_font_size(False);tab.set_fontsize(12)
    for (r,c),cell in tab.get_celld().items():
        cell.set_edgecolor('#d2dfe4')
        if r==0:cell.set_facecolor('#e4eef2');cell.set_text_props(weight='bold')
    rows=[]
    for c in m['candidates']:
        rows.append([rn[c['readout']],sn[c['strategy']],an[c['aggregation']],f"{100*c['auroc']:.2f}",
            f"[{100*c['ci95_lower']:.2f}, {100*c['ci95_upper']:.2f}]",
            f"{100*c['delta_vs_matched']:+.2f} [{100*c['delta_ci95_lower']:+.2f}, {100*c['delta_ci95_upper']:+.2f}]",f"{c['mean_patch_count']:.1f}"])
    fig.text(.04,.674,'12组全部报告：差值对照保持同一读出、同一聚合方式，仅改变选区',fontsize=14,weight='bold')
    ax=fig.add_axes([.04,.22,.92,.42]);ax.axis('off')
    tab=ax.table(cellText=rows,colLabels=['读出','选区','聚合','AUROC / %','95%区间 / %','相对匹配全图 Δ百分点 [95%区间]','Patch均数'],cellLoc='center',bbox=[0,0,1,1],colWidths=[.20,.10,.07,.08,.15,.31,.09])
    tab.auto_set_font_size(False);tab.set_fontsize(11)
    for (r,c),cell in tab.get_celld().items():
        cell.set_edgecolor('#d2dfe4')
        cell.set_facecolor('#e4eef2' if r==0 else ('#f0f8fa' if r<=6 else '#fff3ea'))
        if r==0:cell.set_text_props(weight='bold')
    lines=[]
    for s,x in m['selection_stats'].items():lines.append(f"{sn[s]}：均值{x['mean']:.2f}，中位{x['median']:.1f}，范围{x['min']:.0f}至{x['max']:.0f}")
    fig.text(.04,.168,'有效生成Token的选区数量：'+'；'.join(lines),fontsize=11)
    fig.text(.04,.12,'同一原始视觉隐藏态：直接分支0次最终Norm，Norm分支每Patch1次；完整词表Shannon熵。所有非特殊生成Token统一平均。',fontsize=11)
    fig.text(.04,.079,'2000次同样本配对Bootstrap，按实际正确/错误数量分层；全部区间未经多重比较调整。未按结果改阈值、换层或反转方向。',fontsize=11)
    fig.text(.04,.038,'本轮为新的选择题与补边协议；与旧MMVet实验同时改变了数据、生成和输入，不能将差异归因于单一因素。',fontsize=11,color='#555555')
    fig.savefig(out/'fresh_visual_entropy_comparison.png',dpi=180);plt.close(fig)
    # Case review with actual model inputs and exact option labels.
    h=lambda v:html.escape(str(v))
    parts=['<!doctype html><meta charset="utf-8"><title>E049 fresh answers</title><style>body{font:16px system-ui;max-width:1150px;margin:30px auto}img{max-height:360px;max-width:48%}pre{white-space:pre-wrap}section{border-top:2px solid #387e8c;margin-top:25px}</style>',
        f'<h1>100条全新回答与确定选项判分</h1><p>正确{m["correct"]} / 错误{m["errors"]}，格式失败{m["parse_failures"]}。左原图；右实际模型输入。非AI主观判题。</p>']
    for c,r in zip(read(out/'plan.json')['cases'],read(out/'results.json')):
        parts.append(f'<section><h2>{h(r["id"])} · {"正确" if r["correct_label"] else "错误"}</h2><img src="inputs/{r["id"]}/image.png"><img src="inputs/{r["id"]}/model_input.png"><pre>{h(r["question"])}</pre><p>模型回答：{h(r["answer"])}；解析：{h(r["parsed_option"])}；标准选项：{h(r["reference_option"])}；格式失败：{h(r["parse_failed"])}</p></section>')
    (out/'answers_review_zh.html').write_text('\n'.join(parts),encoding='utf-8')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mode',choices=['prepare','run','analyze','render'],required=True);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    a=p.parse_args()
    if a.mode in ('prepare','run'):
        {'prepare':prepare,'run':run}[a.mode](a.output_dir,a.config)
    else:
        {'analyze':analyze,'render':render}[a.mode](a.output_dir)
