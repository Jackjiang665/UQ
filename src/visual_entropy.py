"""Visual preprocessing, vocabulary readout and Patch entropy reductions used by E053."""
import hashlib
import itertools


def array_sha(a):return hashlib.sha256(a.tobytes()).hexdigest()


def padded_input(image,processor):
    import numpy as np
    from PIL import Image
    size=max(image.size);left=(size-image.width)//2;top=(size-image.height)//2
    background=tuple(int(v*255) for v in processor.image_processor.image_mean)
    square=Image.new('RGB',(size,size),background);square.paste(image,(left,top))
    assert np.array_equal(np.asarray(square)[top:top+image.height,left:left+image.width],np.asarray(image))
    # Native resize of a square produces a square; its center crop removes nothing.
    assert processor.image_processor.size['shortest_edge']==336
    assert processor.image_processor.crop_size==dict(height=336,width=336)
    rect=[left*336/size,top*336/size,(left+image.width)*336/size,(top+image.height)*336/size]
    fractions=[]
    for i in range(576):
        row,col=divmod(i,24);x,y=col*14,row*14
        area=max(0,min(x+14,rect[2])-max(x,rect[0]))*max(0,min(y+14,rect[3])-max(y,rect[1]))
        fractions.append(1-area/196)
    g=dict(original_size=list(image.size),square_size=size,padding_offset=[left,top],background_rgb=background,
        content_box_model=rect,padding_fraction=fractions,content_removed=False)
    return square,g


def independent_checks(n,scores,cfg):
    """Recompute selected sets and scores without the reused mask/reducer code."""
    import numpy as np
    independently_averaged=n['attention_by_head'].astype(np.float64).mean(0)
    assert np.allclose(independently_averaged,n['attention_mean'],atol=1e-7,rtol=1e-6)
    a=n['attention_mean'].astype(np.float64)
    mass=a.sum(-1);w=a/mass[:,None];keep=n['keep_mask'];h=n['entropies'].astype(np.float64)
    assert keep.any() and np.isfinite(h).all() and h.shape==(2,576)
    assert np.array_equal(w,n['normalized_attention']) and np.array_equal(mass,n['visual_mass'])
    assert np.array_equal(n['full_ids'][0,n['prediction_positions']+1],n['generated_ids'][0])
    assert np.array_equal(n['prediction_positions'],np.arange(n['prompt_length'].item()-1,n['prompt_length'].item()+n['generated_ids'].shape[1]-1))
    error=0.
    for si,strategy in enumerate(cfg['selection_strategies']):
        independent=[]
        for ti,row in enumerate(w):
            order=np.lexsort((np.arange(576),-row))
            if strategy=='top8':k=8
            else:
                k=0;total=0.
                while total<cfg['cumulative_thresholds'][strategy]:
                    total+=float(row[order[k]]);k+=1
            indices=order[:k];assert n['counts'][si,ti]==k
            assert np.array_equal(np.flatnonzero(n['selection_masks'][si,ti]),np.sort(indices))
            independent.append([[float(h[ri,indices].mean()),float(np.average(h[ri,indices],weights=row[indices]))] for ri in range(2)])
        vals=np.asarray(independent) # [T,readout,aggregation]
        for ri,readout in enumerate(cfg['readouts']):
            for ai,aggregation in enumerate(cfg['aggregations']):
                expected=vals[keep,ri,ai].mean();key=f'{readout}__{strategy}__{aggregation}'
                error=max(error,abs(expected-scores[key]));assert abs(expected-scores[key])<1e-10
    for ri,readout in enumerate(cfg['readouts']):
        assert abs(h[ri].mean()-scores[readout+'__full_mean'])<1e-12
        assert abs((w@h[ri])[keep].mean()-scores[readout+'__full_weighted'])<1e-12
    assert abs(n['output_entropy'][keep].mean()-scores['output_entropy'])<1e-12
    return dict(status='PASS',max_score_difference=error,visual_count=576,generated_targets_align=True,
        independent_selection_and_reduction=True,counts=n['counts'][:,keep].tolist(),
        entropy_range=[float(h.min()),float(h.max())],visual_mass=mass[keep].tolist())


def decode(model, tokenizer, hidden, target_ids=None, apply_norm=True):
    """hidden[M,D] -> full-vocabulary entropy and Top10, chunked; no top10 renormalization."""
    import torch
    results = []
    for start in range(0, hidden.shape[0], 32):
        h = hidden[start:start+32].to(device=model.device, dtype=model.dtype)
        if apply_norm:
            h = model.model.language_model.norm(h)
        z = model.lm_head(h).float()
        logp = torch.log_softmax(z, -1)
        ent = -(logp.exp() * logp).sum(-1)
        val, ids = torch.topk(logp, 10, dim=-1)
        assert torch.isfinite(z).all() and torch.isfinite(ent).all()
        for j in range(len(h)):
            item = dict(entropy_nats=float(ent[j]), hidden_rms=float(hidden[start+j].float().square().mean().sqrt()),
                        top10=[dict(id=int(i), token=tokenizer.convert_ids_to_tokens(int(i)),
                                    text=tokenizer.decode([int(i)]), probability=float(v.exp())) for i,v in zip(ids[j], val[j])])
            if target_ids is not None:
                target = int(target_ids[start+j]); score = z[j, target]
                item.update(target_id=target, target_token=tokenizer.convert_ids_to_tokens(target),
                            target_text=tokenizer.decode([target]), target_probability=float(logp[j,target].exp()),
                            target_nll_nats=float(-logp[j,target]), target_rank=int((z[j]>score).sum())+1)
            results.append(item)
    return results


def select(attention,cfg):
    """Blind to hidden states, entropy and labels. One common selection for both readouts."""
    import numpy as np
    a=np.asarray(attention,dtype=np.float64)
    assert a.ndim==2 and a.shape[1]==576 and np.isfinite(a).all() and (a>=0).all()
    mass=a.sum(1);assert (mass>1e-12).all()
    w=a/mass[:,None]
    order=np.argsort(-w,axis=1,kind='stable')
    cumulative=np.take_along_axis(w,order,axis=1).cumsum(1)
    masks=[];counts=[];coverage=[]
    for strategy in cfg['selection_strategies']:
        k=np.full(len(a),cfg['top8'],dtype=np.int64) if strategy=='top8' else np.array([
            int(np.searchsorted(row,cfg['cumulative_thresholds'][strategy],side='left'))+1 for row in cumulative])
        assert ((k>=1)&(k<=576)).all()
        mask=np.zeros_like(a,dtype=bool)
        for t,kk in enumerate(k):mask[t,order[t,:kk]]=True
        selected_mass=(w*mask).sum(1)
        if strategy!='top8':
            threshold=cfg['cumulative_thresholds'][strategy]
            assert (selected_mass>=threshold-1e-12).all()
            assert all(kk==1 or cumulative[t,kk-2]<threshold for t,kk in enumerate(k))
        assert np.array_equal(mask.sum(1),k)
        masks.append(mask);counts.append(k);coverage.append(selected_mass)
    return w,mass,np.stack(masks),np.stack(counts),np.stack(coverage),order


def aggregate(h,w,masks,keep,cfg):
    import numpy as np
    h=np.asarray(h,dtype=np.float64);assert h.shape==(576,) and np.isfinite(h).all()
    token=[];scores={}
    for si,strategy in enumerate(cfg['selection_strategies']):
        mask=masks[si]
        average=(mask*h[None,:]).sum(1)/mask.sum(1)
        weighted=(w*mask*h[None,:]).sum(1)/(w*mask).sum(1)
        token.append(np.stack([average,weighted]))
        scores[strategy+'__mean']=float(average[keep].mean())
        scores[strategy+'__weighted']=float(weighted[keep].mean())
    return scores,np.stack(token)


def methods(cfg):
    return [(r,s,a,f'{r}__{s}__{a}') for r,s,a in itertools.product(cfg['readouts'],cfg['selection_strategies'],cfg['aggregations'])]
