"""Render the E052 frequency maps and browseable 100-image patch atlas."""
import argparse
import csv
import html
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import PowerNorm
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from plotting import configure_fonts
configure_fonts(plt, font_manager)
READOUTS = ('direct','rmsnorm')
NAMES = ('直接 LM Head','最终 RMSNorm + LM Head')
WORDS = ('kwiet','anch')


def save_aggregate(out, data, targets, content):
    figure, axes = plt.subplots(2,4,figsize=(16,8.7),layout='constrained')
    scale = PowerNorm(gamma=.45,vmin=0,vmax=35)
    for i, method in enumerate(READOUTS):
        for j, token in enumerate(targets):
            hit = data[method+'_top_ids'][:,:,0] == token
            count = (hit & content).sum(0)
            total = content.sum(0)
            rate = np.divide(count,total,out=np.full(576,np.nan),where=total>0)
            for k, (stat, caption) in enumerate([(hit.mean(0),'全部 Patch'),(rate,'仅无补边 Patch')]):
                axis = axes[i,2*j+k]
                heatmap = axis.imshow(stat.reshape(24,24)*100,norm=scale,cmap='magma')
                axis.set_title(f'{NAMES[i]} · {WORDS[j]}\n{caption}',fontsize=11)
                axis.set_xticks([0,5,11,17,23]); axis.set_yticks([0,5,11,17,23])
                axis.set_xlabel('列');axis.set_ylabel('行')
    figure.colorbar(heatmap,ax=axes,label='该位置的 Top-1 出现率（%）',shrink=.76,ticks=[0,1,2,5,10,20,35],extend='max')
    figure.suptitle('100题中两个词表项作为 Top-1 的空间分布',fontsize=18)
    figure.savefig(out/'position_heatmaps.png',dpi=165)
    plt.close(figure)


def render_tiles(out, data, targets, inputs):
    directory = out / 'maps'
    directory.mkdir(exist_ok=True)
    font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',15)
    label_font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',12)
    size = 192
    cmap = plt.get_cmap('viridis')
    for i, ident in enumerate(data['ids']):
        with Image.open(inputs / ident / 'model_input.png') as source:
            source = source.convert('RGB').resize((size,size),Image.Resampling.LANCZOS)
        tiles = Image.new('RGB',(5*(size+9)+9,244),'white')
        draw = ImageDraw.Draw(tiles)
        draw.text((9,6),f'{ident} · 模型输入',font=font,fill='#153a48')
        tiles.paste(source,(9,31))
        for branch, method in enumerate(READOUTS):
            for j, token in enumerate(targets):
                x = 9 + (branch*2+j+1)*(size+9)
                draw.text((x,6),f'{"直接" if branch==0 else "RMSNorm"} · {WORDS[j]}',font=font,fill='#153a48')
                p = data[method+'_p_target'][i,:,j].reshape(24,24)
                rgb = (cmap(np.sqrt(p))[:,:,:3]*255).astype('uint8')
                heat = Image.fromarray(rgb).resize((size,size),Image.Resampling.NEAREST)
                tiles.paste(Image.blend(source,heat,.58),(x,31))
                hit = data[method+'_top_ids'][i,:,0] == token
                for patch in np.flatnonzero(hit):
                    y,c = divmod(int(patch),24)
                    left,top = x+c*8,31+y*8
                    draw.rectangle((left,top,left+7,top+7),outline='#ffe590')
                draw.text((x,225),f'Top-1 {int(hit.sum())} · 最高概率 {p.max()*100:.2f}%',font=label_font,fill='#153a48')
        tiles.save(directory/f'{ident}.png',optimize=True)


def render_page(out, data, tokens, scores):
    def escape(value):
        return html.escape(str(value))

    source = json.loads((out/'summary.json').read_text(encoding='utf-8'))
    with (out/'image_frequencies.csv').open(encoding='utf-8-sig',newline='') as stream:
        image_rows = {(r['id'],r['readout'],r['word'].lstrip('▁')):r for r in csv.DictReader(stream)}
    fragments = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>CV-Bench 100题 Patch 词表分布</title>',
    '<style>body{margin:2rem auto;padding:0 1rem;max-width:1100px;font:16px system-ui;color:#193544}a{color:#17657b}img{max-width:100%}table{border-collapse:collapse;width:100%;margin:1rem 0}td,th{border:1px solid #c8dada;padding:6px;text-align:left}th{background:#e7f0f1}section{border-top:2px solid #a7c2c5;margin-top:1rem;padding-top:1rem}.hint{background:#eef5f7;padding:12px}details{margin:1rem 0}summary{cursor:pointer;font-weight:bold}</style>',
    '<h1>CV-Bench 100题 Patch 词表分布</h1><p>第25个解码块、100×576 个视觉 Patch，两种读出共享原隐藏状态。原回答和标签来自 E049。补充词表概率按完整词表在 CPU 上计算。</p>',
    '<p class="hint">金色方框标出该词为 Top-1 的位置。底色显示该词的概率，取平方根后上色以显出低概率变化，四图使用同一色阶。Top-1 与高概率分别统计。分母包括原模型的补边，内容区域结果也单独提供。</p>',
    '<p><a href="README.md">主要发现与口径</a> · <a href="image_frequencies.csv">逐图目标词频</a> · <a href="image_word_rankings.csv">逐图高频词榜</a> · <a href="word_frequencies.csv">全词表词频</a> · <a href="region_statistics.csv">区域统计</a> · <a href="target_patch_occurrences.csv.gz">出现位置与词表熵</a> · <a href="readout_diagnostics.csv">读出诊断</a></p>',
    '<img src="position_heatmaps.png" alt="Top-1出现率空间分布"><h2>两个词的总体频次</h2><table><tr><th>读出</th><th>词</th><th>Top-1 Patch</th><th>至少1个 Top-1 的图</th><th>Top-10 Patch</th><th>P≥10%</th><th>P≥50%</th><th>Top-1 中位熵</th></tr>']
    for r in source['global_summary']:
        fragments.append(f'<tr><td>{r["readout"]}</td><td>{escape(r["word"])}</td><td>{r["top1"]}/{r["patches"]}</td><td>{r["images_with_top1"]}/100</td><td>{r["top10"]}</td><td>{r["p_ge_10"]}</td><td>{r["p_ge_50"]}</td><td>{r["top1_entropy_median"]:.3f}</td></tr>')
    fragments.append('</table><h2>每张图的 Top-1 次数</h2><p>先显示两张墙面题，其余按两个词在直接读出中占据 Top-1 的合计数量排序。</p><table><tr><th>案例</th><th>题目</th><th>回答 / 标准</th><th>对错</th><th>直接 kwiet / anch</th><th>Norm kwiet / anch</th></tr>')
    def count(ident,method):
        return [int(image_rows[ident,method,w]['top1']) for w in WORDS]
    order = ['2d_0143','2d_0313'] + sorted(set(scores)-{'2d_0143','2d_0313'},key=lambda ident:(-sum(count(ident,'direct')),ident))
    for ident in order:
        sample = scores[ident]
        a,b = count(ident,'direct'),count(ident,'rmsnorm')
        label = '正确' if sample['correct'] else '错误'
        fragments.append(f'<tr><td><a href="#{ident}">{ident}</a></td><td>{escape(sample["question"])}</td><td>{escape(sample["model_answer"])} / {escape(sample["reference_answer"])}</td><td>{label}</td><td>{a[0]} / {a[1]}</td><td>{b[0]} / {b[1]}</td></tr>')
    fragments.append('</table><h2>逐图分布</h2>')
    for ident in order:
        i = int(np.flatnonzero(data['ids']==ident)[0])
        sample = scores[ident]
        label = '正确' if sample['correct'] else '错误'
        fragments.append(f'<section id="{ident}"><h3>{ident} · {label} · 模型 {escape(sample["model_answer"])} / 标准 {escape(sample["reference_answer"])}</h3><p>{escape(sample["question"])}</p>')
        fragments.append(f'<a href="maps/{ident}.png"><img loading="lazy" src="maps/{ident}.png" alt="{ident} 的四张词概率图"></a>')
        for method, name in zip(READOUTS,NAMES):
            values, counts = np.unique(data[method+'_top_ids'][i,:,0],return_counts=True)
            common = sorted(zip(values,counts),key=lambda item:(-item[1],item[0]))[:8]
            terms = ' · '.join(f'{escape(tokens[str(v)])} × {n}' for v,n in common)
            fragments.append(f'<p>{name}最常见 Top-1：{terms}</p>')
        fragments.append('<a href="#">回顶部</a></section>')
    (out/'index.html').write_text('\n'.join(fragments)+'</html>',encoding='utf-8')


def main(out, inputs, score_path):
    with np.load(out/'patch_vocabulary.npz',allow_pickle=False) as archive:
        data = dict(archive)
    tokens = json.loads((out/'tokens.json').read_text(encoding='utf-8'))
    targets = json.loads((out/'config.json').read_text(encoding='utf-8'))['target_ids']
    scores = {r['id']:r for r in json.loads(score_path.read_text(encoding='utf-8'))}
    save_aggregate(out,data,targets,data['padding']<1e-6)
    render_tiles(out,data,targets,inputs)
    render_page(out,data,tokens,scores)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--scores',type=Path,required=True)
    args = parser.parse_args()
    main(args.output_dir,args.inputs,args.scores)
