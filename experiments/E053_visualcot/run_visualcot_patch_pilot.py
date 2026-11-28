"""Fixed-answer VisualCoT pilot with the E049 measurement and an aligned VAUQ baseline."""
import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from common import read, sha256, write_json
from visual_entropy import aggregate, array_sha, decode, independent_checks, padded_input, select

SUBSETS = ('gqa', 'textcap', 'textvqa')


def runtime_config(out, plan):
    """Only host paths and GPU resource limits can differ from the frozen plan."""
    cfg = dict(plan['config'])
    path = out/'execution.json'
    if path.is_file():
        overrides = read(path)
        permitted = {'model_path','gpu_candidates','min_free_mib','memory_fraction'}
        assert overrides.keys() <= permitted
        cfg.update(overrides)
        assert Path(cfg['model_path']).name == cfg['model_revision']
    return cfg


def prepare(out, assets, cache_path, config_path):
    source = read(assets / 'data_manifest.json')
    config = read(config_path)
    cache = read(cache_path)
    assert len(source['rows']) == len(cache) == 1500
    assert sha256(cache_path) == source['author_cache_sha256']
    assert source['revision'] == config['visualcot_revision']
    assert read(assets / 'status.json')['status'] == 'PASS'
    selected = []
    for subset in SUBSETS:
        pool = [row for row in source['rows'] if row['source'] == subset]
        assert len(pool) == 500
        chosen = sorted(pool, key=lambda row: hashlib.sha256(
            f"{config['selection_key']}|{row['id']}".encode()).digest())[:config['per_subset']]
        selected.extend(chosen)
    assert len({row['id'] for row in selected}) == config['sample_count']
    # Check a distinct source in each of the first two smoke cases.
    order = {s: iter([row for row in selected if row['source'] == s]) for s in SUBSETS}
    selected = [next(order[s]) for _ in range(config['per_subset']) for s in SUBSETS]

    out.mkdir(parents=True, exist_ok=False)
    cases = []
    for row in selected:
        cached = cache[str(row['idx'])]
        assert cached == row['author_cache_entry'] and cached['gt_ans'] == row['answer']
        assert cached['question'].replace('\\n', '\n') == row['question_for_model']
        assert type(cached['label']) is bool and len(cached['generated_ids']) == 1
        assert len(cached['generated_ids'][0]) > 0
        x0, y0, x1, y1 = json.loads(row['bbox'])
        assert 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1
        image_path = assets / row['image_path']
        assert sha256(image_path) == row['image_sha256']
        target = out / 'inputs' / row['id']
        target.mkdir(parents=True)
        shutil.copy2(image_path, target / 'image.png')
        cases.append(dict(id=row['id'], source=row['source'], cache_index=row['idx'],
                          annotation_row=row['annotation_row'], image_sha256=row['image_sha256'],
                          image_size=row['image_size'], question=row['question_for_model'],
                          original_cache_question=cached['question'], reference=row['answer'],
                          answer=cached['ans'], answer_ids=cached['generated_ids'],
                          correct_label=cached['label'], bbox=[x0, y0, x1, y1]))
    write_json(out / 'plan.json', dict(config=config, config_sha256=sha256(config_path),
               source_manifest_sha256=sha256(assets / 'data_manifest.json'),
               author_cache_sha256=sha256(cache_path), cases=cases))
    shutil.copy2(config_path, out / 'config_frozen.json')
    write_json(out / 'status.json', dict(status='PREPARED', expected=len(cases), completed=0,
               generation_calls=0, forward_calls=0))
    print(json.dumps({'status':'PREPARED', 'n':len(cases), 'correct':sum(c['correct_label'] for c in cases),
                      'unique_images':len({c['image_sha256'] for c in cases}),
                      'plan_sha256':sha256(out / 'plan.json')}, ensure_ascii=False))


def projected_bbox(pixel_bbox, geometry):
    left, top = geometry['padding_offset']
    scale = 336 / geometry['square_size']
    return [(v + (left if i % 2 == 0 else top)) * scale for i,v in enumerate(pixel_bbox)]


def attach_annotations(out, annotations):
    plan = read(out / 'plan.json')
    annotation_paths = {s:annotations/f'{s}.json' for s in SUBSETS}
    sources = {s:read(path) for s,path in annotation_paths.items()}
    records = {}
    for case in plan['cases']:
        row = sources[case['source']][case['annotation_row']]
        assert json.loads(row['conversations'][1]['value'])==case['bbox']
        assert row['conversations'][3]['value']==case['reference']
        assert row['image'][0]==row['image'][1].split('###')[0]
        pixel_bbox = json.loads(row['image'][1].split('###')[1])
        w,h = case['image_size']
        x0,y0,x1,y1 = pixel_bbox
        assert 0<=x0<x1<=w and 0<=y0<y1<=h
        size = max(w,h)
        offset = [(size-w)//2,(size-h)//2]*2
        delta = max(abs((coord+off)*336/size-v*336)
                    for coord,off,v in zip(pixel_bbox,offset,case['bbox']))
        # The published normalized entries are rounded to 3 decimals. Image[1]
        # serializes crop coordinates as integer pixels, which can add <1 pixel.
        assert delta <= 336*(0.0005+1/size)+1e-8
        records[case['id']] = dict(original_xyxy_pixels=pixel_bbox, normalized_square_xyxy=case['bbox'],
                                   max_abs_difference_model_pixels=delta)
    write_json(out/'bbox_sources.json',dict(plan_sha256=sha256(out/'plan.json'),
               annotation_sha256={s:sha256(path) for s,path in annotation_paths.items()},records=records))
    print('PASS:',len(records),'original and normalized bbox pairs, maximum model-pixel delta',
          max(row['max_abs_difference_model_pixels'] for row in records.values()))


def intersection_fractions(box):
    x0, y0, x1, y1 = box
    return [max(0, min(col*14+14, x1)-max(col*14, x0)) *
            max(0, min(row*14+14, y1)-max(row*14, y0)) / 196
            for row in range(24) for col in range(24)]


def check_inputs(out):
    """Check all boxes against original image hashes and E049's exact padding geometry."""
    from PIL import Image, ImageDraw
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    plan = read(out / 'plan.json')
    assert sha256(out / 'config_frozen.json') == plan['config_sha256']
    annotations = read(out/'bbox_sources.json')
    assert annotations['plan_sha256']==sha256(out/'plan.json')
    clip = SimpleNamespace(image_mean=plan['config']['image_mean'], size={'shortest_edge':336},
                           crop_size={'height':336, 'width':336})
    reviews = out / 'input_checks'
    reviews.mkdir(exist_ok=True)
    cases = []
    for case in plan['cases']:
        path = out / 'inputs' / case['id'] / 'image.png'
        assert sha256(path) == case['image_sha256']
        image = Image.open(path).convert('RGB')
        assert list(image.size) == case['image_size']
        square, geom = padded_input(image, SimpleNamespace(image_processor=clip))
        box = projected_bbox(annotations['records'][case['id']]['original_xyxy_pixels'], geom)
        frac = intersection_fractions(box)
        assert math.isclose(sum(frac)*196, (box[2]-box[0])*(box[3]-box[1]), abs_tol=1e-7)
        assert all(f + p <= 1.00000001 for f,p in zip(frac, geom['padding_fraction']))
        review = square.resize((336,336),Image.Resampling.BICUBIC)
        ImageDraw.Draw(review).rectangle(box, outline='#ff2718', width=2)
        review.save(reviews / f"{case['id']}.png")
        cases.append(dict(id=case['id'], bbox_model=box, geometry=geom, bbox_overlap=frac))
    write_json(out / 'input_checks.json', dict(status='PASS', plan_sha256=sha256(out / 'plan.json'),
             bbox_sources_sha256=sha256(out/'bbox_sources.json'),cases=cases,
             geometry_overlay='CPU bicubic preview of the 336-square model coordinates'))
    print('PASS:',len(cases),'input hashes, image dimensions and bbox/padding geometry')


def check_processor(out):
    os.environ.update(CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                      OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
    import torch
    from PIL import Image
    from transformers import AutoConfig
    from aligned_llava import load_processor

    plan = read(out/'plan.json')
    checks = read(out/'input_checks.json')
    model_path = runtime_config(out,plan)['model_path']
    processor = load_processor(model_path)
    image_token = AutoConfig.from_pretrained(model_path,local_files_only=True).image_token_index
    results = []
    for case, checked in zip(plan['cases'],checks['cases']):
        assert case['id']==checked['id']
        ids = case['answer_ids'][0]
        answer = processor.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)
        assert answer.strip()==case['answer'].strip()
        image = Image.open(out/'inputs'/case['id']/'image.png').convert('RGB')
        square,geometry = padded_input(image,processor)
        geometry['background_rgb'] = list(geometry['background_rgb'])
        assert geometry==checked['geometry']
        conversation = [{'role':'user','content':[{'type':'text','text':case['question']},{'type':'image','image':square}]}]
        prompt = processor.apply_chat_template(conversation,add_generation_prompt=True)
        inputs = processor(text=prompt,images=square,return_tensors='pt')
        vision = int((inputs.input_ids==image_token).sum())
        assert inputs.pixel_values.shape==(1,3,336,336) and vision==576
        kept = sum(t not in processor.tokenizer.all_special_ids for t in ids)
        assert kept>0
        results.append(dict(id=case['id'],vision_tokens=vision,scored_non_special_tokens=kept,
                            prompt_length=int(inputs.input_ids.shape[1]),
                            cpu_pixel_sha256=array_sha(inputs.pixel_values.numpy())))
    assert len(results)==len(plan['cases'])==30 and not torch.cuda.is_initialized()
    write_json(out/'cpu_input_compatibility.json',dict(status='PASS',n=len(results),cuda_initialized=False,
               plan_sha256=sha256(out/'plan.json'),cases=results))
    print('PASS:',len(results),'cached answers, checkpoint processor, and 576 visual tokens per case; CPU only')


def readout_and_scores(adapter, cache, cfg, captured, out, ci):
    import numpy as np
    import torch

    model = adapter.model
    h = captured['h']
    hidden_hash = array_sha(h.numpy())
    readouts = {}
    entropy_error = {}
    norm_counts = {}
    counter = {'rows':0}

    def norm_hook(module, args, value):
        counter['rows'] += len(args[0])

    handle = model.model.language_model.norm.register_forward_hook(norm_hook)
    try:
        for name in cfg['readouts']:
            before = counter['rows']
            readouts[name] = decode(model, adapter.tokenizer, h, apply_norm=(name=='rmsnorm'))
            norm_counts[name] = counter['rows']-before
            assert norm_counts[name] == (576 if name=='rmsnorm' else 0)
    finally:
        handle.remove()
    assert hidden_hash == array_sha(h.numpy())
    entropy = np.array([[item['entropy_nats'] for item in readouts[name]] for name in cfg['readouts']], dtype=np.float32)
    if ci < 2:
        for i,name in enumerate(cfg['readouts']):
            x = h[:32].to(device=model.device,dtype=model.dtype)
            if name=='rmsnorm':
                x = model.model.language_model.norm(x)
            lp = model.lm_head(x).double().cpu().log_softmax(-1)
            entropy_error[name] = float(np.max(np.abs((-(lp.exp()*lp).sum(-1)).numpy()-entropy[i,:32])))
            assert entropy_error[name] < 3e-5
    keep = cache['keep_mask']
    heads = captured['heads']
    attention = heads.float().mean(0).numpy()
    weights, mass, masks, counts, coverage, order = select(attention,cfg)
    scores = {'output_entropy':float(cache['output_entropy'][keep].mean())}
    token_scores = []
    for i, name in enumerate(cfg['readouts']):
        values, tokens = aggregate(entropy[i],weights,masks,keep,cfg)
        scores.update({f'{name}__{key}':value for key,value in values.items()})
        scores[f'{name}__full_mean'] = float(entropy[i].astype(np.float64).mean())
        scores[f'{name}__full_weighted'] = float((weights @ entropy[i].astype(np.float64))[keep].mean())
        token_scores.append(tokens)
    cache.update(visual_hidden=h.numpy(), entropies=entropy, attention_by_head=heads.numpy(), attention_mean=attention,
                 normalized_attention=weights, visual_mass=mass, selection_masks=masks, counts=counts,
                 coverage=coverage, order=order, token_scores=np.stack(token_scores))
    verification = independent_checks(cache,scores,cfg)
    write_json(out / 'patch_top10.json',readouts)
    return scores, dict(e049_independent=verification, norm_rows=norm_counts, fp64_reference_error=entropy_error,
                        hidden_sha256=hidden_hash)


def collect_case(adapter, case, checked, cfg, out, ci):
    import numpy as np
    import torch
    from PIL import Image
    from scipy.stats import entropy as scipy_entropy

    ident = case['id']
    image = Image.open(out / 'inputs' / ident / 'image.png').convert('RGB')
    square, geometry = padded_input(image,adapter.processor)
    geometry['background_rgb'] = list(geometry['background_rgb'])
    assert geometry == checked['geometry']
    answer,ids = adapter.cache_answer(square, dict(question=case['question'],ans=case['answer'],generated_ids=case['answer_ids']))
    inputs = adapter._prepare_inputs(square,case['question'])
    pq = inputs.input_ids.shape[1]
    full = torch.cat([inputs.input_ids,ids],-1)
    model = adapter.model
    vision = (full[0]==model.config.image_token_index).nonzero(as_tuple=True)[0]
    assert len(vision)==576 and torch.equal(vision,torch.arange(vision[0],vision[-1]+1,device=vision.device))
    query = torch.arange(pq-1,pq+ids.shape[1]-1,device=adapter.device)
    assert torch.equal(full[0,query+1],ids[0])
    keep = np.array([int(v) not in adapter.tokenizer.all_special_ids for v in ids[0].cpu()],dtype=bool)
    assert keep.any()
    sequence_length = full.shape[1]
    captured = {}

    def hidden_hook(module, args, output):
        value = output[0] if isinstance(output,tuple) else output
        captured['h'] = value[0].index_select(0,vision).detach().cpu().clone()

    def attention_hook(module, args, output):
        weights = output[1]
        assert weights.shape==(1,32,sequence_length,sequence_length)
        rows = weights[0].index_select(1,query)
        future = max(float(rows[:,i,int(q)+1:].abs().max()) for i,q in enumerate(query))
        suffix = float(weights[0,:,vision[0]:vision[-1]+1,vision[-1]+1:].abs().max())
        row_error = float((rows.float().sum(-1)-1).abs().max())
        assert future==0 and suffix==0 and row_error<.002
        captured['heads'] = rows.index_select(-1,vision).detach().cpu().clone()
        captured['causal'] = dict(future=future, visual_to_suffix=suffix, max_row_sum_error=row_error)

    block = model.model.language_model.layers[cfg['layer_index']]
    handles = [block.register_forward_hook(hidden_hook),block.self_attn.register_forward_hook(attention_hook)]
    try:
        original = adapter.get_logits(square,case['question'],ids)
    finally:
        for handle in handles:
            handle.remove()
    assert adapter.context['original_evidence']['position_assertions']==32
    destination = out / 'cases' / ident
    destination.mkdir(parents=True,exist_ok=False)
    pixels = inputs.pixel_values.cpu().numpy()
    restored = pixels[0].transpose(1,2,0)*np.asarray(adapter.processor.image_processor.image_std)+np.asarray(adapter.processor.image_processor.image_mean)
    Image.fromarray(np.clip(np.rint(restored*255),0,255).astype(np.uint8)).save(destination / 'model_input.png')
    logp = original.float().log_softmax(-1)
    cache = dict(keep_mask=keep,generated_ids=ids.cpu().numpy(),prompt_length=np.array(pq),
                 full_ids=full.cpu().numpy(),prediction_positions=query.cpu().numpy(),visual_positions=vision.cpu().numpy(),
                 output_entropy=(-(logp.exp()*logp).sum(-1)).numpy().astype(np.float64),
                 original_logits=original.numpy(),padding_fraction=np.asarray(geometry['padding_fraction']),
                 bbox_overlap=np.asarray(checked['bbox_overlap']))
    scores, audit = readout_and_scores(adapter,cache,cfg,captured,destination,ci)
    # Keep the baseline E026 answer-token domain, salience reduction and bit entropy.
    masked = adapter.get_logits_masked(square,case['question'],ids,cfg['topk_ratio'],(cfg['layer_start'],cfg['layer_end']))
    zero_logits,_,_ = adapter.controlled_forward(0)
    torch.testing.assert_close(original,zero_logits,atol=cfg['gpu_control_atol'],rtol=cfg['gpu_control_rtol'])
    h,h_mask = [float(scipy_entropy(v.float().softmax(-1).numpy(), axis=-1, base=2).mean()) for v in (original,masked)]
    info = h_mask-h
    full_indices = adapter.masked_indices.numpy()
    relative = np.searchsorted(cache['visual_positions'],full_indices)
    assert len(relative)==int(cfg['topk_ratio']*576) and np.array_equal(cache['visual_positions'][relative],full_indices)
    cache.update(masked_logits=masked.numpy(),zero_mask_logits=zero_logits.numpy(),vauq_mask_indices=relative,
                 vauq_salience=adapter.context['original_evidence']['salience'].float().numpy())
    scores.update(vauq=h-cfg['alpha']*info,vauq_entropy_bits=h,vauq_masked_entropy_bits=h_mask,vauq_is_bits=info)
    np.savez_compressed(destination / 'features.npz',**cache)
    record = dict(**case, bbox_model=checked['bbox_model'], scores=scores, included_tokens=int(keep.sum()),
                  generation=adapter.generation, geometry=geometry, causal=captured['causal'], checks=audit,
                  vauq_masked_attention_max=max(adapter.masked_evidence['masked_attention_max_by_layer']),
                  features_sha256=sha256(destination / 'features.npz'))
    assert answer == case['answer']
    write_json(destination / 'record.json',record)
    return record


def run(out):
    from gpu import gpu_snapshot
    plan = read(out / 'plan.json')
    cfg = runtime_config(out,plan)
    inputs = read(out / 'input_checks.json')
    assert inputs['status']=='PASS' and inputs['plan_sha256']==sha256(out / 'plan.json')
    assert inputs['bbox_sources_sha256']==sha256(out/'bbox_sources.json')
    assert sha256(out / 'config_frozen.json')==plan['config_sha256']
    assert not (out/'cases').exists(), 'Use a new output directory for a rerun after partial execution'
    candidates = cfg.get('gpu_candidates',[cfg['gpu_index']])
    initial = [gpu_snapshot(index,cfg) for index in candidates]
    eligible = next((snapshot for snapshot in initial if snapshot['available']),None)
    snapshots = []
    if eligible is not None:
        cfg['gpu_index'] = eligible['gpu_index']
    for i in range(cfg['idle_samples']):
        if eligible is None:
            break
        snapshots.append(gpu_snapshot(cfg['gpu_index'],cfg))
        if not snapshots[-1]['available']:
            break
        if i+1<cfg['idle_samples']:
            time.sleep(1)
    write_json(out / 'gpu_preflight.json',dict(initial=initial,idle_checks=snapshots))
    state = dict(expected=len(plan['cases']),completed=0,generation_calls=0,judge_calls=0,forward_calls=0)

    def update(status, **fields):
        state.update(status=status, **fields)
        write_json(out / 'status.json',state)
        print(json.dumps(state),flush=True)

    if len(snapshots)!=cfg['idle_samples'] or not snapshots[-1]['available']:
        update('WAITING_FOR_FREE_GPU',gpu=initial,last_idle_check=snapshots[-1] if snapshots else None);return
    os.environ.update(CUDA_VISIBLE_DEVICES=snapshots[-1]['gpu_uuid'], HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      CUBLAS_WORKSPACE_CONFIG=':4096:8', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    reference_binding = out/'e049_runtime_binding.json'
    if not reference_binding.is_file():
        raise FileNotFoundError(f'Copy the E049 runtime binding to {reference_binding} before running E053.')
    model_files = read(reference_binding)['model_file_sha256']
    for filename,digest in model_files.items():
        assert sha256(Path(cfg['model_path']) / filename)==digest,filename
    live = gpu_snapshot(cfg['gpu_index'],cfg)
    if not live['available']:
        update('WAITING_FOR_FREE_GPU',gpu=live);return
    import torch
    from aligned_llava import AlignedLlava
    torch.set_num_threads(cfg['cpu_threads'])
    torch.manual_seed(cfg['seed'])
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(cfg['memory_fraction'],0)
    records = []
    try:
        update('LOADING_MODEL',gpu_index=cfg['gpu_index'],gpu_uuid=live['gpu_uuid'])
        adapter = AlignedLlava(cfg)
        with torch.inference_mode():
            for i,(case,checked) in enumerate(zip(plan['cases'],inputs['cases'])):
                assert case['id']==checked['id']
                live = gpu_snapshot(cfg['gpu_index'],cfg)
                assert all(int(p[1])==os.getpid() for p in live['processes']), 'Another compute process appeared'
                records.append(collect_case(adapter,case,checked,cfg,out,i))
                if i == 1:
                    write_json(out / 'smoke2.json',dict(status='PASS',cases=[r['checks'] for r in records]))
                update('SMOKE2_PASS' if i==1 else 'RUNNING',completed=i+1,forward_calls=(i+1)*3,last_id=case['id'])
        assert len(records)==cfg['sample_count']
        write_json(out / 'results.json',records)
        update('INFERENCE_COMPLETE',peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,
               results_sha256=sha256(out / 'results.json'), model_file_sha256=model_files)
    except Exception as error:
        update('FAILED',error=repr(error));raise


def analyze(out):
    import numpy as np
    plan = read(out / 'plan.json')
    state = read(out / 'status.json')
    assert state['status']=='INFERENCE_COMPLETE' and sha256(out / 'results.json')==state['results_sha256']
    records = read(out / 'results.json')
    assert [r['id'] for r in records]==[r['id'] for r in plan['cases']]
    table = []
    for record in records:
        ident = record['id']
        path = out / 'cases' / ident / 'features.npz'
        assert sha256(path)==record['features_sha256']
        with np.load(path,allow_pickle=False) as n:
            bbox = n['bbox_overlap']
            inside = bbox > 0
            content = n['padding_fraction'] < 1-1e-8
            keep = n['keep_mask']
            weights = n['normalized_attention'][keep]
            fields = dict(bbox_touching_patches=int(inside.sum()),
                          bbox_fractional_area_patches=float(bbox.sum()),
                          bbox_attention_fractional=float((weights @ bbox).mean()),
                          bbox_attention_touch=float((weights @ inside).mean()))
            for i,strategy in enumerate(plan['config']['selection_strategies']):
                select = n['selection_masks'][i,keep]
                fields[f'{strategy}_mean_bbox_overlap'] = float(((select*bbox).sum(1)/select.sum(1)).mean())
                fields[f'{strategy}_mean_padding_fraction'] = float(((select*n['padding_fraction']).sum(1)/select.sum(1)).mean())
            for i,readout in enumerate(plan['config']['readouts']):
                h = n['entropies'][i]
                fields[f'{readout}_bbox_entropy'] = float(np.average(h,weights=bbox))
                fields[f'{readout}_content_outside_entropy'] = float(h[content & ~inside].mean()) if (content & ~inside).any() else None
        table.append(dict(id=ident,source=record['source'],correct=record['correct_label'],question=record['question'],
                          reference=record['reference'],answer=record['answer'],answer_tokens=record['included_tokens'],
                          **fields,**record['scores']))
    with (out/'response_scores_and_bbox.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    groups = {s:[r for r in table if r['source']==s] for s in SUBSETS}
    summary = {s:dict(n=len(rows),correct=sum(r['correct'] for r in rows),
                     mean_bbox_attention_fraction=float(np.mean([r['bbox_attention_fractional'] for r in rows])),
                     mean_top8_bbox_overlap=float(np.mean([r['top8_mean_bbox_overlap'] for r in rows])))
               for s,rows in groups.items()}
    write_json(out / 'summary.json',dict(subsets=summary,n=len(table),scope='30-case descriptive pilot',rows=table))
    write_json(out / 'status.json',dict(**{k:v for k,v in state.items() if k!='status'},status='COMPLETE'))


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode',choices=['prepare','attach-annotations','check-inputs','check-processor','run','analyze'])
    ap.add_argument('out',type=Path)
    ap.add_argument('--assets',type=Path)
    ap.add_argument('--cache',type=Path)
    ap.add_argument('--config',type=Path)
    ap.add_argument('--annotations',type=Path)
    args = ap.parse_args()
    if args.mode=='prepare':
        prepare(args.out,args.assets,args.cache,args.config)
    elif args.mode=='attach-annotations':
        attach_annotations(args.out,args.annotations)
    else:
        {'check-inputs':check_inputs,'check-processor':check_processor,'run':run,'analyze':analyze}[args.mode](args.out)
