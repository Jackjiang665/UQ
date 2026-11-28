"""Summarize patch vocabulary frequencies, geometry, entropy and frozen-readout diagnostics."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from PIL import Image

READOUTS = ('direct', 'rmsnorm')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_csv(path, rows):
    opener = gzip.open if path.suffix == '.gz' else Path.open
    with opener(path, 'wt', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def image_regions(data, inputs):
    row, col = np.indices((24, 24)).reshape(2, -1)
    content = data['padding'] < 1e-6
    content_edge = np.zeros_like(content)
    luminance_std = np.zeros(content.shape)
    for i, ident in enumerate(data['ids']):
        valid = content[i]
        min_distance = np.minimum.reduce((row-row[valid].min(), row[valid].max()-row,
                                          col-col[valid].min(), col[valid].max()-col))
        content_edge[i] = valid & (min_distance < 2)
        with Image.open(inputs / ident / 'model_input.png') as image:
            luminance = np.asarray(image.convert('L'), dtype=float)
        assert luminance.shape == (336, 336)
        luminance_std[i] = luminance.reshape(24,14,24,14).transpose(0,2,1,3).reshape(576,196).std(axis=1)
    low_texture, high_texture = np.quantile(luminance_std[content], [.25, .75])
    return {'all': np.ones_like(content), 'content': content,
            'content_edge2': content_edge, 'content_interior': content & ~content_edge,
            'partial_padding': ~content & (data['padding'] < 1-1e-6),
            'full_padding': data['padding'] >= 1-1e-6,
            'canvas_edge2': np.broadcast_to((row<2)|(row>=22)|(col<2)|(col>=22),content.shape),
            'low_texture_content': content & (luminance_std <= low_texture),
            'high_texture_content': content & (luminance_std >= high_texture)}, luminance_std


def mean(values):
    return float(np.mean(values)) if len(values) else None


def median(values):
    return float(np.median(values)) if len(values) else None


def summarize(out, inputs, score_path):
    config = read(out / 'config.json')
    token_ids = config['target_ids']
    tokens = read(out / 'tokens.json')
    scores = {r['id']: r for r in read(score_path)}
    with np.load(out / 'patch_vocabulary.npz', allow_pickle=False) as archive:
        data = dict(archive)
    ids = data['ids']
    assert len(ids) == len(scores) == 100 and set(ids) == scores.keys()
    groups, luminance_std = image_regions(data, inputs)
    top8 = np.zeros((100,576), dtype=bool)
    for i, attention in enumerate(data['attention']):
        top8[i, np.lexsort((np.arange(576), -attention))[:8]] = True
    groups.update(attention_top8=top8, attention_80=data['selected80'].astype(bool))
    for task in ('Count', 'Relation'):
        groups[task] = np.broadcast_to(np.array([scores[i]['task']==task for i in ids])[:,None], top8.shape)
    for correct in (True, False):
        groups['correct' if correct else 'wrong'] = np.broadcast_to(np.array([scores[i]['correct']==correct for i in ids])[:,None], top8.shape)
    global_rows, image_rows, region_rows, position_rows, word_rows, mechanism, occurrences = [], [], [], [], [], [], []
    image_word_rows = []
    for ri, readout in enumerate(READOUTS):
        top_ids = data[readout+'_top_ids']
        top_p = data[readout+'_top_p']
        entropy = data['cached_h'][:,ri,:]
        entropy_q25 = float(np.quantile(entropy, .25))
        low_entropy = entropy <= entropy_q25
        for i, ident in enumerate(ids):
            for cut, metric in [(1,'top1'),(10,'top10')]:
                terms, counts = np.unique(top_ids[i,:,:cut],return_counts=True)
                ranked = sorted(zip(terms, counts),key=lambda item:(-item[1],item[0]))[:20]
                for rank, (token, count) in enumerate(ranked,1):
                    image_word_rows.append(dict(id=ident,readout=readout,metric=metric,rank=rank,
                        token_id=int(token),word=tokens[str(token)],patches=int(count)))
        for region in ('all', 'content', 'full_padding', 'attention_top8'):
            mask = groups[region]
            flat_ids = top_ids[mask]
            top1_counts = np.bincount(flat_ids[:,0], minlength=config['vocab_size'])
            top10_counts = np.bincount(flat_ids.ravel(), minlength=config['vocab_size'])
            word_ids = np.union1d(np.flatnonzero(top1_counts), np.flatnonzero(top10_counts))
            for token in word_ids:
                hit = (top_ids[:,:,0] == token) & mask
                word_rows.append(dict(readout=readout, region=region, token_id=int(token), word=tokens[str(token)],
                                      patches=int(mask.sum()), top1=int(top1_counts[token]), top10=int(top10_counts[token]),
                                      images_with_top1=int(hit.any(1).sum()), p_top1_median=median(top_p[:,:,0][hit]),
                                      entropy_top1_median=median(entropy[hit])))
        for j, token in enumerate(token_ids):
            word = tokens[str(token)]
            p = data[readout+'_p_target'][:,:,j]
            top1 = top_ids[:,:,0] == token
            top10 = (top_ids == token).any(-1)
            exact_rank = data[readout+'_target_rank'][:,:,j]
            assert np.array_equal(top1, exact_rank==1)
            assert np.array_equal(top10, exact_rank<=10)
            for name, mask in groups.items():
                hit = top1 & mask
                region_rows.append(dict(readout=readout, word=word, region=name, patches=int(mask.sum()),
                    top1=int(hit.sum()), top1_rate=mean(top1[mask]), top10=int((mask&top10).sum()),
                    images_with_top1=int(hit.any(1).sum()), p_ge_10=int((mask&(p>=.1)).sum()), p_ge_50=int((mask&(p>=.5)).sum()),
                    top1_p_median=median(p[hit]), top1_entropy_median=median(entropy[hit]), entropy_median=median(entropy[mask]),
                    top1_low_entropy_rate=mean(low_entropy[hit]), low_entropy_rate=mean(low_entropy[mask]),
                    entropy_q25=entropy_q25, top1_p_ge10_rate=mean((p[hit]>=.1))))
            for index in range(576):
                valid = groups['content'][:,index]
                padded = groups['full_padding'][:,index]
                position_rows.append(dict(readout=readout, word=word, patch=index, row=index//24, col=index%24,
                    top1_images=int(top1[:,index].sum()), top10_images=int(top10[:,index].sum()), average_probability=float(p[:,index].mean()),
                    content_n=int(valid.sum()), content_top1_n=int(top1[valid,index].sum()), content_top1_rate=mean(top1[valid,index]),
                    full_padding_n=int(padded.sum()), full_padding_top1_n=int(top1[padded,index].sum()), full_padding_top1_rate=mean(top1[padded,index])))
            for i, ident in enumerate(ids):
                sample = scores[ident]
                image_rows.append(dict(id=ident, task=sample['task'], correct=sample['correct'], question=sample['question'],
                    model_answer=sample['model_answer'], reference_answer=sample['reference_answer'], output_entropy=sample['output_entropy'],
                    full_entropy=sample[readout+'__full_mean'], selected80_entropy=sample[readout+'__cumulative80__mean'],
                    readout=readout, word=word, top1=int(top1[i].sum()), top10=int(top10[i].sum()),
                    top1_content=int((top1[i]&groups['content'][i]).sum()), content_n=int(groups['content'][i].sum()),
                    top1_full_padding=int((top1[i]&groups['full_padding'][i]).sum()), full_padding_n=int(groups['full_padding'][i].sum()),
                    p_ge_10=int((p[i]>=.1).sum()), p_ge_50=int((p[i]>=.5).sum()), max_p=float(p[i].max()),
                    top1_entropy_median=median(entropy[i,top1[i]]), top8_top1=int((top1[i]&top8[i]).sum())))
            for i, index in np.argwhere(top10 | (p>=.1)):
                occurrences.append(dict(id=ids[i], readout=readout, word=word, patch=int(index), row=int(index//24), col=int(index%24),
                    rank=int(exact_rank[i,index]), probability=float(p[i,index]), entropy=float(entropy[i,index]),
                    winner=tokens[str(top_ids[i,index,0])], winner_p=float(top_p[i,index,0]),
                    padding=float(data['padding'][i,index]), visual_attention=float(data['attention'][i,index]),
                    attention_top8=bool(top8[i,index]), attention_80=bool(data['selected80'][i,index]),
                    hidden_rms=float(data['hidden_rms'][i,index]), sink_ratio=float(data['sink_ratio'][i,index]),
                    luminance_std=float(luminance_std[i,index])))
            sink = data['sink_ratio'] >= config['sink_threshold']
            row_summary = next(r for r in region_rows if r['readout']==readout and r['word']==word and r['region']=='all')
            global_rows.append(dict(**row_summary, top1_remaining_entropy_median=median(entropy[~top1]),
                top10_images=int(top10.any(1).sum()), p_top1_ge_50_rate=mean((p[top1]>=.5))))
            direct_winner = data['direct_top_ids'][:,:,0]
            for group, mask in [('all', groups['all']), ('content', groups['content']), ('full_padding', groups['full_padding']),
                                ('attention_top8', top8), ('other_patches', ~top1)]:
                if group != 'other_patches':
                    mask = mask & top1
                without = data['direct_without_sink_dims_winner'] == token
                mechanism.append(dict(readout=readout, word=word, group=group, count=int(mask.sum()),
                    sink_threshold_rate=mean(sink[mask]), sink_ratio_median=median(data['sink_ratio'][mask]),
                    hidden_rms_median=median(data['hidden_rms'][mask]),
                    attention_median=median(data['attention'][mask]),
                    p_original_median=median(p[mask]), p_scalar_only_median=median(data['scalar_only_p_target'][:,:,j][mask]),
                    p_rmsnorm_median=median(data['rmsnorm_p_target'][:,:,j][mask]),
                    p_direct_without_sink_dims_median=median(data['direct_without_sink_dims_p_target'][:,:,j][mask]),
                    entropy_scalar_only_median=median(data['scalar_only_h'][mask]),
                    entropy_direct_without_sink_dims_median=median(data['direct_without_sink_dims_h'][mask]),
                    both_readouts_top1_rate=mean((data['rmsnorm_top_ids'][:,:,0][mask]==token) & (direct_winner[mask]==token)),
                    direct_without_sink_dims_top1_rate=mean(without[mask])))
    word_rows.sort(key=lambda r: (r['readout'],r['region'],-r['top1'],-r['top10'],r['token_id']))
    for name, rows in [('global_summary.csv',global_rows),('word_frequencies.csv',word_rows),('image_frequencies.csv',image_rows),
                       ('image_word_rankings.csv',image_word_rows),
                       ('region_statistics.csv',region_rows),('position_statistics.csv',position_rows),
                       ('readout_diagnostics.csv',mechanism),('target_patch_occurrences.csv.gz',occurrences)]:
        write_csv(out / name,rows)
    payload = dict(global_summary=global_rows, region_statistics=region_rows,
                   readout_diagnostics=mechanism,
                   original_labels_preserved=True,
                   unique_images=100, exact_targets=token_ids,
                   rankings={f'{mode}_{region}_{sort}': sorted([r for r in word_rows if r['readout']==mode and r['region']==region],
                       key=lambda r:(-r[sort],r['token_id']))[:20]
                       for mode in READOUTS for region in ('all','content','attention_top8') for sort in ('top1','top10')})
    (out/'summary.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--scores', type=Path, required=True)
    args = parser.parse_args()
    summarize(args.output_dir, args.inputs, args.scores)
