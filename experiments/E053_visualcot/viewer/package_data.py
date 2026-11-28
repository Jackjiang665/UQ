"""Package E053's verified CPU exports for a browser opened with file://."""
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import shutil


HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE.parents[2] / 'artifacts' / 'E053_visualcot'
LABELS = {
    'output_entropy': ('输出预测熵','nats'),
    'direct__full_mean': ('全图均值 · 直接','nats'),
    'direct__cumulative80__mean': ('80%选区均值 · 直接','nats'),
    'rmsnorm__cumulative80__weighted': ('80%选区加权 · RMSNorm','nats'),
    'vauq': ('VAUQ · 原口径','bits'),
    'vauq_non_special': ('VAUQ · 对齐答案 Token','bits'),
}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_csv(source, name):
    with (source / 'auroc_analysis' / name).open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def write_script(path, target, payload):
    path.write_text(f'{target} = '+json.dumps(payload,ensure_ascii=True,separators=(',',':'))+';\n',encoding='utf-8')


def package(source, dist):
    with gzip.open(source/'visualcot_viewer'/'grids.json.gz','rt',encoding='utf-8') as stream:
        grids = json.load(stream)
    expected = hashlib.sha256((source/'results.json').read_bytes()).hexdigest()
    assert expected == grids['E053_results_sha256'] == read_json(source/'status.json')['results_sha256']
    scores = {r['id']:r for r in read_csv(source, 'response_scores.csv')}
    spatial = {r['id']:r for r in read_json(source/'summary.json')['rows']}
    tokens = defaultdict(list)
    for row in read_csv(source, 'tokens.csv'):
        tokens[row['id']].append(row)
    results = read_json(source/'results.json')
    assert len(results)==len(grids['cases'])==len(scores)==30
    dist.mkdir(parents=True, exist_ok=False)
    for name in ('index.html', 'app.js', 'style.css'):
        shutil.copy2(HERE / name, dist / name)
    assets = dist / 'assets'
    assets.mkdir()
    cases = []
    for serial, record in enumerate(results,1):
        ident = record['id']
        grid = grids['cases'][ident]
        local = source/'cases'/ident
        original, actual = f'{ident}-original.png',f'{ident}-model.png'
        shutil.copy2(source/'inputs'/ident/'image.png',assets/original)
        shutil.copy2(local/'model_input.png',assets/actual)
        top_vocab = read_json(local/'patch_top10.json')
        labels = {}
        branches = []
        for mode in ('direct','rmsnorm'):
            assert len(top_vocab[mode])==len(grid['entropy'][0])==576
            branch = []
            for item in top_vocab[mode]:
                pairs = []
                for entry in item['top10']:
                    labels[entry['id']] = entry['token']
                    pairs.extend((entry['id'],round(entry['probability'],9)))
                branch.append(pairs)
            branches.append(branch)
        write_script(assets/f'{ident}-vocab.js',f'window.VISCO_VOCAB["{ident}"]',dict(labels=labels,branches=branches))
        total = len(grid['attention'])
        assert total==len(tokens[ident])==len(record['generation']['tokens'])
        answer_tokens = []
        for i,row in enumerate(tokens[ident]):
            assert int(row['token_idx'])==i and row['token']==record['generation']['tokens'][i]
            answer_tokens.append(dict(raw=row['token'],position=int(row['prediction_position']),
                included=grid['keep'][i],output=float(row['output_entropy']),patch=float(row['direct__cumulative80__mean']),
                vauq=float(row['vauq_non_special'])))
        method_scores = []
        for key,(label,unit) in LABELS.items():
            value = float(scores[ident][key])
            rank = 1+sum(float(r[key])>value for r in scores.values())
            method_scores.append(dict(label=label,unit=unit,value=value,rank=rank))
        record_spatial = spatial[ident]
        cases.append(dict(number=serial,id=ident,source=record['source'],correct=record['correct_label'],
            question=record['question'].split('\nNOTE:',1)[0],answer=record['answer'],reference=record['reference'],
            original='assets/'+original,model='assets/'+actual, size=record['geometry']['original_size'],
            contentBox=record['geometry']['content_box_model'],box=record['bbox_model'],
            area=record_spatial['bbox_fractional_area_patches']/576,attentionInBox=record_spatial['bbox_attention_fractional'],
            tokenTop8Overlap=record_spatial['top8_mean_bbox_overlap'],scores=method_scores,tokens=answer_tokens,
            **{key:grid[key] for key in ('attention','keep','entropy','bbox','padding','top8')}))
    write_script(dist/'cases.js','window.VISCO_CASES',cases)
    print(f'{len(cases)} cases and {sum(len(r["tokens"]) for r in cases)} decoded positions packaged')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ARTIFACTS / 'source')
    parser.add_argument('--out', type=Path, default=ARTIFACTS / 'viewer')
    args = parser.parse_args()
    package(args.source, args.out)
