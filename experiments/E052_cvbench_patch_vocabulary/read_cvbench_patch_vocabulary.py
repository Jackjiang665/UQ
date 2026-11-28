"""Project the E049 cached visual states into the exact checkpoint vocabulary on CPU."""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

TARGET_IDS = (25145, 23791)
TARGET_WORDS = ('▁kwiet', '▁anch')
SINK_DIMS = (1415, 2533)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def project(out, threads, source, model_path=None):
    os.environ.update(CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    import torch
    from safetensors import safe_open
    from transformers import AutoConfig
    from transformers.models.llama.modeling_llama import LlamaRMSNorm
    from aligned_llava import load_processor
    from common import sha256, write_json
    plan = read_json(source / 'plan.json')
    records = read_json(source / 'results.json')
    assert read_json(source / 'status.json')['status'] == 'COMPLETE'
    assert len(records) == len({r['id'] for r in records}) == 100
    binding = read_json(source / 'runtime_binding.json')
    model_dir = Path(model_path or plan['config']['model_path'])
    eps = AutoConfig.from_pretrained(str(model_dir), local_files_only=True).text_config.rms_norm_eps
    index = read_json(model_dir / 'model.safetensors.index.json')['weight_map']
    head_key, = [k for k in index if k.endswith('lm_head.weight')]
    norm_key, = [k for k in index if k.endswith('model.norm.weight')]
    files = {index[key] for key in (head_key, norm_key)}
    for name in files:
        assert sha256(model_dir / name) == binding['model_file_sha256'][name]
    with safe_open(str(model_dir / index[head_key]), framework='pt', device='cpu') as file:
        weight = file.get_tensor(head_key).float()
    norm = LlamaRMSNorm(4096, eps=eps).float().eval()
    with safe_open(str(model_dir / index[norm_key]), framework='pt', device='cpu') as file:
        norm.weight.data.copy_(file.get_tensor(norm_key).float())
    tokenizer = load_processor(str(model_dir)).tokenizer
    assert tuple(tokenizer.convert_ids_to_tokens(list(TARGET_IDS))) == TARGET_WORDS
    assert weight.shape == (32064, 4096)
    torch.set_num_threads(threads)
    torch.set_float32_matmul_precision('highest')
    out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__, out / 'projection_source.py.txt')
    metadata = dict(target_ids=TARGET_IDS, target_words=TARGET_WORDS, sink_dims=SINK_DIMS,
                    sink_threshold=20, high_probability_thresholds=[.10, .50],
                    low_entropy_definition='bottom quartile of cached patch entropy across all 57600 patches, separately by readout',
                    model=str(model_dir), source_run=str(source), threads=threads,
                    layer_index=24, case_count=100, patches_per_case=576, vocab_size=32064,
                    source_sha256={name: sha256(source / name) for name in ('plan.json','results.json','runtime_binding.json')},
                    generation_calls=0, backbone_forwards=0)
    write_json(out / 'config.json', metadata)
    arrays = {}
    start_time = time.monotonic()
    dims = list(SINK_DIMS)

    def save_array(key, value, row):
        value = np.asarray(value)
        if key not in arrays:
            arrays[key] = np.empty((100,) + value.shape, dtype=value.dtype)
        arrays[key][row] = value

    def summarize(logits, full):
        log_p = torch.log_softmax(logits, dim=-1)
        prob = log_p.exp()
        result = {'h': -(prob * log_p).sum(dim=-1), 'p_target': prob[:, TARGET_IDS]}
        if full:
            logit_target = logits[:, TARGET_IDS]
            scores, ids = prob.topk(10, dim=-1)
            result.update(top_ids=ids.to(torch.int32), top_p=scores,
                          target_rank=torch.stack([(logits > logit_target[:, j,None]).sum(-1)+1 for j in range(2)], -1).to(torch.int32))
        else:
            result['winner'] = logits.argmax(-1).to(torch.int32)
        return result

    with torch.inference_mode():
        for row, record in enumerate(records):
            ident = record['id']
            path = source / 'cases' / ident / 'features.npz'
            assert sha256(path) == record['features_sha256']
            with np.load(path, allow_pickle=False) as cache:
                raw = torch.from_numpy(cache['visual_hidden']).float()
                assert raw.shape == (576, 4096) and cache['keep_mask'].sum() == 1 and cache['keep_mask'][0]
                assert cache['prediction_positions'][0] == record['prompt_length'] - 1
                for key, value in {'padding': cache['padding_fraction'], 'cached_h': cache['entropies'],
                                   'attention': cache['attention_mean'][0],
                                   'selected80': cache['selection_masks'][2, 0]}.items():
                    save_array(key, value, row)
            rms = raw.square().mean(-1).sqrt()
            save_array('hidden_rms', rms.numpy(), row)
            save_array('sink_values', raw[:, dims].numpy(), row)
            save_array('sink_ratio', (raw[:, dims].abs().amax(-1) / rms).numpy(), row)
            collected = {}
            for chunk in raw.split(144):
                inverse_rms = torch.rsqrt(chunk.square().mean(-1, keepdim=True) + eps)
                direct = chunk @ weight.T
                normalized = norm(chunk) @ weight.T
                # A scalar RMS change preserves ranks. Remove just the two dimensions' exact logit contributions.
                scalar_only = direct * inverse_rms
                without_dims = direct - chunk[:, dims] @ weight[:, dims].T
                for label, logits in [('direct', direct),('rmsnorm', normalized),
                                      ('scalar_only', scalar_only),('direct_without_sink_dims', without_dims)]:
                    for key, value in summarize(logits, label in ('direct','rmsnorm')).items():
                        collected.setdefault(f'{label}_{key}', []).append(value.numpy())
            for key, values in collected.items():
                save_array(key, np.concatenate(values), row)
            if (row + 1) % 5 == 0 or row == 0:
                print(f'{row + 1}/100 {ident} elapsed={time.monotonic()-start_time:.1f}s', flush=True)
    ids = {int(x) for label in ('direct','rmsnorm') for x in np.unique(arrays[f'{label}_top_ids'])}
    ids.update(TARGET_IDS)
    write_json(out / 'tokens.json', {str(i): tokenizer.convert_ids_to_tokens(i) for i in sorted(ids)})
    np.savez_compressed(out / 'patch_vocabulary.npz', ids=np.array([r['id'] for r in records]), **arrays)
    stats = dict(status='COMPLETE', **metadata, cuda_initialized=torch.cuda.is_initialized(),
                 seconds=time.monotonic()-start_time,
                 maximum_cached_entropy_difference={label: float(np.abs(arrays[f'{label}_h']-arrays['cached_h'][:,j]).max())
                                                    for j,label in enumerate(('direct','rmsnorm'))},
                 scalar_top1_agreement=float(np.mean(arrays['scalar_only_winner'] == arrays['direct_top_ids'][:,:,0])))
    assert not stats['cuda_initialized']
    write_json(out / 'projection_status.json', stats)
    print(json.dumps(stats, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--source-run', type=Path, required=True)
    parser.add_argument('--model-path', type=Path)
    args = parser.parse_args()
    project(args.output_dir, args.threads, args.source_run, args.model_path)
