"""Fixed-direction metrics and paired image-cluster bootstrap (CPU only)."""
import numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score


def auc_precompute(y,score):
    order=np.argsort(score,kind="stable")
    s=np.asarray(score)[order]
    bins=np.cumsum(np.r_[True,s[1:]!=s[:-1]])-1
    yy=np.asarray(y)[order]
    def evaluate(weights):
        w=np.asarray(weights)[order]
        pos=np.bincount(bins,weights=w*yy,minlength=int(bins[-1])+1)
        neg=np.bincount(bins,weights=w*(1-yy),minlength=int(bins[-1])+1)
        denom=pos.sum()*neg.sum()
        return float(np.dot(pos,np.cumsum(neg)-0.5*neg)/denom) if denom else float("nan")
    return evaluate


def evaluate_group(rows,replicates=2000,seed=20261104):
    assert all(isinstance(r["correct_label"] if "correct_label" in r else r["correct_option"],bool) for r in rows),"Cannot evaluate correctness metrics before deferred labels are supplied"
    y=np.asarray([not (r["correct_label"] if "correct_label" in r else r["correct_option"]) for r in rows],dtype=int)
    risks=np.asarray([[r["scores"]["vauq"],r["scores"]["entropy"],-r["scores"]["is_score"],r["scores"]["nll"]] for r in rows])
    assert np.isfinite(risks).all()
    names=["vauq","entropy","negative_is","nll_perplexity"]
    result={"samples":len(rows),"errors":int(y.sum()),"correct":int((1-y).sum()),
        "parse_failures":sum(r["parse_failed"] for r in rows),"strict_literal_correct":sum(r["correct_literal"] for r in rows),
        "error_positive":True,"aupr_error_random_baseline":float(y.mean()),"aupr_correct_random_baseline":float((1-y).mean())}
    if len(set(y))<2:
        result["metrics"]=None
        result["reason"]="Only one correctness class; AUROC undefined"
        return result
    _,inverse=np.unique([str(r.get("bootstrap_group",r["image_sha256"])) for r in rows],return_inverse=True)
    groups=int(inverse.max())+1
    funcs=[auc_precompute(y,risks[:,i]) for i in range(4)]
    point=np.asarray([f(np.ones(len(rows))) for f in funcs])
    for i in range(4):
        assert np.isclose(point[i],roc_auc_score(y,risks[:,i]),atol=1e-12,rtol=1e-12)
    rng=np.random.default_rng(seed)
    boot=[]
    for _ in range(replicates):
        counts=np.bincount(rng.integers(groups,size=groups),minlength=groups)
        w=counts[inverse]
        if (w*y).sum() and (w*(1-y)).sum():
            boot.append([f(w) for f in funcs])
    boot=np.asarray(boot)
    assert len(boot)>0
    group_name="ViLP question pair" if any(str(r.get("bootstrap_group","")).startswith("VILP_pair_") for r in rows) else "image_sha256"
    result.update(unique_images=len({r["image_sha256"] for r in rows}),bootstrap_groups=groups,
        bootstrap_replicates=len(boot),bootstrap_unit=group_name+" cluster, paired across scores",bootstrap_seed=seed)
    metrics={}
    for i,name in enumerate(names):
        ci=np.quantile(boot[:,i],[.025,.975]).tolist()
        metrics[name]={"auroc":float(point[i]),"auroc_ci95":ci,
            "aupr_error":float(average_precision_score(y,risks[:,i])),
            "aupr_correct":float(average_precision_score(1-y,-risks[:,i]))}
    result["metrics"]=metrics
    result["paired_delta_vauq_minus"]={names[i]:{"delta":float(point[0]-point[i]),
        "ci95":np.quantile(boot[:,0]-boot[:,i],[.025,.975]).tolist()} for i in [1,2,3]}
    return result


def self_check():
    y=np.array([0,1,0,1,1,0])
    s=np.array([.2,.2,.9,.9,.1,.4])
    f=auc_precompute(y,s)
    for w in [np.ones(6),np.array([2,1,0,3,1,4]),np.array([0,1,2,0,3,1])]:
        assert np.isclose(f(w),roc_auc_score(y,s,sample_weight=w),atol=1e-12,rtol=1e-12)
    for score,target in [(y,1.),(-y,0.),(np.ones(6),.5)]:
        assert np.isclose(auc_precompute(y,score)(np.ones(6)),target,atol=1e-12)
    try:
        evaluate_group([{"correct_label":None}])
    except AssertionError:
        pass
    else:
        raise AssertionError("Deferred labels must be rejected before metric computation")
    return {"status":"PASS","checks":"weighted AUROC with ties/zero weights equals sklearn; perfect/reversed/constant cases; deferred null label rejected"}


if __name__=="__main__":
    print(self_check())


def stats(values):
    import numpy as np
    a=np.asarray(values,dtype=np.float64)
    return dict(n=int(a.size),mean=float(a.mean()),median=float(np.median(a)),min=float(a.min()),max=float(a.max()),
        p10=float(np.quantile(a,.1)),p90=float(np.quantile(a,.9)),std=float(a.std(ddof=0)))
