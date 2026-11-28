"""Render the fixed-answer E053 case review from completed experiment files."""
import argparse
import csv
import html
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def plot_attention(image_path, target, box, weights, top):
    with Image.open(image_path) as source:
        image = source.convert('RGB')
    assert image.size == (336,336)
    # Keep the original pixels readable, with brightness proportional to the
    # square root of per-case visual attention after response averaging.
    strength = np.sqrt(weights.reshape(24,24)/weights.max())
    overlay = np.zeros((24,24,4), dtype=np.uint8)
    overlay[:,:,:3] = (255,164,20)
    overlay[:,:,3] = (strength*160).astype(np.uint8)
    heatmap = Image.fromarray(overlay).resize(image.size,Image.Resampling.NEAREST)
    blended = Image.alpha_composite(image.convert('RGBA'),heatmap).convert('RGB')
    draw = ImageDraw.Draw(blended)
    for rank, patch in enumerate(top,1):
        row,col = divmod(int(patch),24)
        x,y = col*14,row*14
        draw.rectangle((x,y,x+13,y+13),outline='#19f5ff',width=2)
        draw.text((x+3,y+1),str(rank),fill='white',stroke_width=1,stroke_fill='black')
    x0,y0,x1,y1 = box
    draw.rectangle((x0,y0,min(335,x1),min(335,y1)),outline='#ff3030',width=2)
    blended.save(target)


def render(out):
    summary = read(out/'summary.json')
    state = read(out/'status.json')
    results = read(out/'results.json')
    assert state['status']=='COMPLETE' and len(results)==summary['n']==30
    output = out/'attention_maps'
    output.mkdir(exist_ok=True)
    sections = []
    entries = []
    e = html.escape
    for record, row in zip(results,summary['rows']):
        ident = record['id']
        assert ident==row['id']
        case = out/'cases'/ident
        with np.load(case/'features.npz',allow_pickle=False) as raw:
            weight = raw['normalized_attention'][raw['keep_mask']].mean(0)
            bbox = raw['bbox_overlap']
            padding = raw['padding_fraction']
            entropy = raw['entropies']
        top = np.lexsort((np.arange(len(weight)),-weight))[:8]
        plot_attention(case/'model_input.png',output/f'{ident}.png',record['bbox_model'],weight,top)
        decoded = read(case/'patch_top10.json')
        title = f'{ident} · {record["source"]} · {"正确" if row["correct"] else "错误"}'
        label = '正确' if row['correct'] else '错误'
        head = f'<section id="{ident}"><h2>{e(title)}</h2><div class="panels">'
        head += f'<a href="attention_maps/{ident}.png"><img src="attention_maps/{ident}.png" loading="lazy" alt="视觉注意力与证据框"></a>'
        question = record['question'].split('\nNOTE:',1)[0]
        head += f'<div><p><b>{e(question)}</b></p><p>参考答案 {e(record["reference"])}<br>缓存回答 {e(record["answer"])}</p>'
        head += f'<p>证据框面积占网格 {bbox.mean():.2%}<br>证据框视觉注意力（面积加权） {row["bbox_attention_fractional"]:.2%}<br>逐 Token Top-8 平均重叠 {row["top8_mean_bbox_overlap"]:.2%}</p>'
        head += f'<p>输出预测熵 {row["output_entropy"]:.4f} nats<br>直接·全图 {row["direct__full_mean"]:.4f} / 80%区 {row["direct__cumulative80__mean"]:.4f}<br>Norm·全图 {row["rmsnorm__full_mean"]:.4f} / 80%区 {row["rmsnorm__cumulative80__mean"]:.4f}<br>VAUQ {row["vauq"]:.4f} bits</p>'
        head += f'<p><a href="inputs/{ident}/image.png">原图</a> · <a href="cases/{ident}/patch_top10.json">完整576个 Patch 的词表读出</a></p></div></div>'
        table = ['<table><thead><tr><th>编号</th><th>Patch</th><th>视觉注意力</th><th>入框面积</th><th>补边面积</th><th>直接读出</th><th>最终 RMSNorm 读出</th></tr></thead><tbody>']
        for rank,index in enumerate(top,1):
            patch = int(index)
            texts = []
            for ri, mode in enumerate(('direct','rmsnorm')):
                item = decoded[mode][patch]
                words = ' · '.join(f'{e(word["token"])} {word["probability"]:.2%}' for word in item['top10'][:3])
                assert abs(item['entropy_nats']-entropy[ri,patch])<1e-5
                texts.append(f'{words}<br>H={entropy[ri,patch]:.3f} nats')
            table.append(f'<tr><td>{rank}</td><td>{patch}</td><td>{weight[patch]:.2%}</td><td>{bbox[patch]:.1%}</td><td>{padding[patch]:.1%}</td><td>{texts[0]}</td><td>{texts[1]}</td></tr>')
        sections.append(head+''.join(table)+'</tbody></table></section>')
        entries.append(f'<tr><td><a href="#{ident}">{ident}</a></td><td>{e(record["source"])}</td><td>{label}</td><td>{bbox.mean():.2%}</td><td>{row["bbox_attention_fractional"]:.2%}</td><td>{row["top8_mean_bbox_overlap"]:.2%}</td><td>{e(question)}</td></tr>')
    header = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>VisualCoT 30题视觉读出</title><style>
    body{margin:2rem auto;padding:0 1rem;max-width:1150px;font:16px system-ui;color:#183544}a{color:#145e76}h2{margin-top:2rem}table{border-collapse:collapse;width:100%;margin:1rem 0}td,th{border:1px solid #c9dada;padding:.45rem;text-align:left}th{background:#ecf4f4}.panels{display:flex;gap:2rem;flex-wrap:wrap}.panels img{width:336px;max-width:100%}section{margin-top:2rem;border-top:2px solid #cadcdf}.note{background:#edf4f6;padding:1rem}
    </style><h1>VisualCoT 30题证据框与视觉 Patch 读出</h1>
    <p class="note">红框为标注证据框，青框为答案各非特殊 Token 平均注意力最高的8个位置。热图按每图峰值缩放，用于查看位置。表中的 Top-8 重叠按每个 Token 先选区再平均。证据框注意力将每个 Patch 权重按入框面积分摊。</p>
    <p>每题沿用作者回答与正确性标签。此页显示描述性实验结果，VAUQ 与 Patch 方法使用相同的补边模型输入。</p>
    <p><a href="response_scores_and_bbox.csv">30题分数与空间统计</a> · <a href="repeated_subwords.json">重复子词计数</a> · <a href="config_frozen.json">冻结配置</a> · <a href="smoke2.json">两题技术核验</a></p>
    <table><thead><tr><th>题目ID</th><th>来源</th><th>作者判分</th><th>框面积</th><th>框注意力</th><th>Top-8 重叠</th><th>问题</th></tr></thead><tbody>'''
    (out/'index.html').write_text(header+''.join(entries)+'</tbody></table>'+''.join(sections)+'</html>',encoding='utf-8')
    print('Rendered',len(sections),'cases')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    render(parser.parse_args().out)
