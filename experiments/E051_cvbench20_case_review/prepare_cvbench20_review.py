"""E051: balanced review gallery from existing E049/E050 caches, no generation."""
import argparse,hashlib,json,os,shutil
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from E050_cvbench2d_error_analysis.analyze_cvbench_error_cases import read,export,prepare_case_records,decode_cases
from common import ROOT,sha256,write_json

def prepare(out, config_path, model_path=None):
    import numpy as np
    selection_path=Path(__file__).with_name('case_selection.json')
    cfg=read(config_path);selection=read(selection_path)
    src=ROOT/cfg['source_run'];prior=ROOT/cfg['source_analysis']
    assert sha256(prior/'sample_scores_and_flags.json')==selection['source_scores_sha256']
    rows=read(prior/'sample_scores_and_flags.json');records=read(src/'results.json')
    assert len(rows)==100 and sum(r['correct'] for r in rows)==68
    out.mkdir(parents=True,exist_ok=False)
    shutil.copy2(config_path,out/'config_frozen.json')
    shutil.copy2(selection_path,out/'case_selection.json')
    shutil.copy2(__file__,out/'preparation_source.py.txt')
    selected=selection['unique_ids'];assert len(selected)==len(set(selected))==20
    checks=[];reused=[]
    for ident in selected:
        r=next(x for x in records if x['id']==ident);row=next(x for x in rows if x['id']==ident)
        assert r['correct_label']==row['correct']
        p=src/'cases'/ident/'features.npz';assert sha256(p)==r['features_sha256']
        with np.load(p,allow_pickle=False) as n:
            assert hashlib.sha256(n['visual_hidden'].tobytes()).hexdigest()==r['raw_hidden_sha256']
            assert n['keep_mask'].sum()==1 and n['keep_mask'][0]
            assert int(n['prediction_positions'][0])==r['prompt_length']-1
        for name,key in [('image.png','image_sha256'),('model_input.png','model_input_sha256')]:
            assert sha256(src/'inputs'/ident/name)==r[key]
        checks.append(dict(id=ident,feature_sha256=r['features_sha256'],raw_hidden_sha256=r['raw_hidden_sha256']))
    cases=prepare_case_records(out,src,rows,selection['slots'],cfg)
    for c in cases:
        ident=c['sample']['id'];old=prior/'cases'/ident
        if (old/'top10_decode.json').exists():
            oldcase=read(old/'case.json')
            assert oldcase['source_features_sha256']==c['source_features_sha256']
            assert [p['patch_index'] for p in oldcase['patches']]==[p['patch_index'] for p in c['patches']]
            shutil.copy2(old/'top10_decode.json',out/'cases'/ident/'top10_decode.json');reused.append(ident)
    write_json(out/'cases.json',cases)
    chosen=[next(r for r in rows if r['id']==ident) for ident in selected]
    export(out/'selected_scores.csv',chosen);write_json(out/'selected_scores.json',chosen)
    export(out/'selection_slots.csv',selection['slots'])
    for task in ['Count','Relation']:
        rr=[r for r in chosen if r['task']==task]
        assert len(rr)==10 and sum(r['correct'] for r in rr)==5
    write_json(out/'cache_checks.json',dict(status='PASS',source_binding=read(prior/'binding.json'),
        selected_checks=checks,reused_top10_ids=reused,common_source_n=100,case_n=20,
        generation_calls=0,backbone_forwards=0,training_calls=0))
    print(json.dumps(dict(prepared=20,reused_top10=len(reused),new_top10_needed=20-len(reused))),flush=True)
    decode_cases(out,reuse_existing=True,model_path=model_path)

if __name__=='__main__':
    os.environ['CUDA_VISIBLE_DEVICES']=''
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output-dir',type=Path,required=True)
    ap.add_argument('--config',type=Path,default=Path(__file__).with_name('config.json'))
    ap.add_argument('--model-path',type=Path)
    args=ap.parse_args()
    prepare(args.output_dir,args.config,args.model_path)
