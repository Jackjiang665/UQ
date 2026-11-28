"""Render E050 scientific plots and a local image-inclusive review report."""
import argparse,html,json,textwrap
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager,patches,patheffects
from plotting import configure_fonts
configure_fonts(plt,font_manager)
symbol_font=Path('C:/Windows/Fonts/seguisym.ttf')
if symbol_font.exists():
    font_manager.fontManager.addfont(str(symbol_font))
    plt.rcParams['font.family']=list(plt.rcParams['font.family'])+[font_manager.FontProperties(fname=str(symbol_font)).get_name()]
METHODS=['output_entropy','direct__full_mean','direct__cumulative80__mean','rmsnorm__full_mean','rmsnorm__cumulative80__mean']
LABELS=['输出预测熵','直接·全图均值','直接·80%选区均值','Norm·全图均值','Norm·80%选区均值']
GROUPS={'All':'全部','Count':'计数','Relation':'空间关系'}
KINDS={'low_full_entropy_wrong':'全图低熵但答错','high_full_entropy_correct':'全图高熵但答对','full_region_rank_disagreement':'全图/选区排序差异大'}
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(fig,p):fig.savefig(p,dpi=180,facecolor='white');plt.close(fig)
def score_text(x):return f'{x:.4f}'
def percent(x):return f'{100*x:.3f}%' if x>=.0001 else f'{100*x:.2e}%'
def table_style(tab,size=11):
    tab.auto_set_font_size(False);tab.set_fontsize(size)
    for (r,c),cell in tab.get_celld().items():
        cell.set_edgecolor('#d2dee3')
        if r==0:cell.set_facecolor('#e6eff3');cell.set_text_props(weight='bold')
def stats_plots(out):
    summary=read(out/'summary.json');rows=read(out/'sample_scores_and_flags.json');stats={r['group']:r for r in summary['tasks']}
    fig,axes=plt.subplots(1,3,figsize=(17,6),sharex=True)
    for ax,group in zip(axes,['All','Count','Relation']):
        task=stats[group];ms=[r for r in summary['auroc'] if r['group']==group]
        for j,m in enumerate(METHODS):
            r=next(x for x in ms if x['method']==m)
            if r['auroc'] is not None:
                val=r['auroc'];ax.errorbar(val,j,xerr=[[val-r['ci95_low']],[r['ci95_high']-val]],fmt='o',capsize=4,color='#287c94')
                ax.annotate(f'{100*val:.2f}%',(val,j),xytext=(5,8),textcoords='offset points',fontsize=10)
            else:ax.text(.45,j,'单一类别：不可计算')
        ax.set_yticks(range(5));ax.set_yticklabels(LABELS,fontsize=11);ax.set_ylim(4.6,-.7);ax.set_xlim(.15,.95)
        ax.axvline(.5,color='#999999',ls='--',lw=1);ax.grid(axis='x',alpha=.15)
        ax.set_title(f"{GROUPS[group]} n={task['n']}\n正确{task['correct']} / 错误{task['errors']}，准确率{100*task['accuracy']:.2f}%",fontsize=13)
        ax.set_xlabel('错误检测 AUROC')
    fig.suptitle('分任务错误检测：同一批100题、五个已有分数',fontsize=20,y=.98)
    fig.tight_layout(rect=[0,.07,1,.91]);fig.text(.03,.02,'误差条：2000次分层配对Bootstrap的95%区间；分数越高表示错误风险越高。区间未经多重比较调整。',fontsize=11)
    save(fig,out/'task_auroc.png')
    # A compact numerical figure for reporting.
    fig=plt.figure(figsize=(16,6));ax=fig.add_axes([.03,.18,.94,.58]);ax.axis('off');data=[]
    for m,label in zip(METHODS,LABELS):
        row=[label]
        for g in ['All','Count','Relation']:
            x=next(x for x in summary['auroc'] if x['group']==g and x['method']==m)
            row.append('不可计算' if x['auroc'] is None else f"{100*x['auroc']:.2f} [{100*x['ci95_low']:.2f}, {100*x['ci95_high']:.2f}]")
        data.append(row)
    cols=['已有评分方式']+[f"{GROUPS[g]}：n={stats[g]['n']}，对{stats[g]['correct']}/错{stats[g]['errors']}" for g in ['All','Count','Relation']]
    tab=ax.table(cellText=data,colLabels=cols,cellLoc='center',bbox=[0,0,1,1],colWidths=[.25,.25,.25,.25]);table_style(tab,12)
    fig.text(.03,.88,'分任务统计表：错误检测AUROC（%）与95%区间',fontsize=21,weight='bold')
    fig.text(.03,.07,'E050只分析已有E049结果；100题全部有效。Bootstrap seed=20261122，点估计与E049一致，区间的少量差异来自新抽样。',fontsize=11)
    save(fig,out/'task_statistics_table.png')
    corr=read(out/'correlation_matrices.json');fig,axes=plt.subplots(2,3,figsize=(18,11))
    for ri,kind in enumerate(['Pearson','Spearman']):
        for ci,g in enumerate(['All','Count','Relation']):
            ax=axes[ri,ci];matrix=np.asarray(corr['groups'][g][kind]);im=ax.imshow(matrix,vmin=-1,vmax=1,cmap='RdBu_r')
            for y in range(5):
                for x in range(5):ax.text(x,y,f'{matrix[y,x]:.2f}',ha='center',va='center',fontsize=11,color='white' if abs(matrix[y,x])>.65 else 'black')
            ax.set_xticks(range(5));ax.set_xticklabels(LABELS,rotation=35,ha='right',fontsize=10)
            ax.set_yticks(range(5));ax.set_yticklabels(LABELS,fontsize=10);ax.set_title(f'{GROUPS[g]} n={stats[g]["n"]} · {kind}',fontsize=14)
    fig.suptitle('已有分数的相关性：整体与任务内分别观察',fontsize=21)
    fig.tight_layout(rect=[0,.05,.91,.95]);cax=fig.add_axes([.94,.17,.012,.65]);fig.colorbar(im,cax=cax)
    fig.text(.03,.015,'低相关只说明分数变化/排序不同，不等于能提供额外错误检测信息；本轮不训练融合模型，也不作因果解释。',fontsize=11)
    save(fig,out/'score_correlations.png')
    rng=np.random.default_rng(20261122);fig,axes=plt.subplots(3,5,figsize=(19,12))
    for ri,g in enumerate(['All','Count','Relation']):
        rr=rows if g=='All' else [r for r in rows if r['task']==g]
        for ci,m in enumerate(METHODS):
            ax=axes[ri,ci];values=[[r[m] for r in rr if r['correct'] is flag] for flag in [True,False]]
            box=ax.boxplot(values,positions=[0,1],widths=.38,patch_artist=True,showfliers=False,medianprops={'color':'black'})
            for j,(v,patch) in enumerate(zip(values,box['boxes'])):
                color=['#248577','#c55d35'][j];patch.set_facecolor(color);patch.set_alpha(.22)
                ax.scatter(j+rng.uniform(-.17,.17,len(v)),v,s=18,alpha=.65,color=color,edgecolors='none')
            ax.set_xticks([0,1]);ax.set_xticklabels([f'正确 n={len(values[0])}',f'错误 n={len(values[1])}'],fontsize=10)
            ax.set_title(f'{GROUPS[g]} · {LABELS[ci]}',fontsize=12);ax.grid(axis='y',alpha=.12);ax.set_ylabel('缓存熵 / nats')
    fig.suptitle('正确与错误回答的分数分布：每个点对应一题',fontsize=22)
    fig.tight_layout(rect=[0,.045,1,.95]);fig.text(.03,.012,'箱体为四分位范围，横线为中位数。各面板独立纵轴；不同读出的数值尺度不宜直接比较。所有点使用相同有效样本。',fontsize=11)
    save(fig,out/'score_distributions.png')

def case_plots(out):
    cases=read(out/'cases.json');annotations=read(out/'case_notes_zh.json') if (out/'case_notes_zh.json').exists() else {}
    vmax=max(float(np.load(out/'cases'/c['sample']['id']/'case_features.npz')['attention'].max()) for c in cases)*100
    from PIL import Image
    for case in cases:
        s=case['sample'];ident=s['id'];d=out/'cases'/ident;note=annotations.get(ident,{})
        with np.load(d/'case_features.npz',allow_pickle=False) as n:
            attention=n['attention'].reshape(24,24)*100;entropies=n['entropies'].copy()
        fig=plt.figure(figsize=(18,12),facecolor='white');color='#248577' if s['correct'] else '#b7502e'
        fig.text(.03,.969,f"{ident} · {GROUPS[s['task']]} · {'正确' if s['correct'] else '错误'}",fontsize=21,weight='bold',color=color)
        question=note.get('question_zh',s['question']);fig.text(.03,.932,'问题：'+question,fontsize=13)
        fig.text(.03,.902,f"模型回答：{s['model_option']} / {s['model_answer']}     标准答案：{s['reference_option']} / {s['reference_answer']}     预测Token：{case['prediction_token']}，query={case['prediction_position']}",fontsize=12)
        axes=[fig.add_axes(b) for b in [[.03,.49,.22,.35],[.29,.49,.22,.35],[.58,.49,.15,.35],[.77,.49,.15,.35]]]
        axes[0].imshow(Image.open(d/'image.png'));axes[0].set_title('原图',fontsize=15)
        axes[1].imshow(Image.open(d/'model_input.png'));im=axes[1].imshow(attention,extent=(0,336,336,0),cmap='magma',alpha=.53,vmin=0,vmax=vmax,interpolation='nearest')
        axes[1].set_title(f"预测选项时视觉注意力\n视觉总量 {100*s['visual_attention_mass']:.2f}%",fontsize=13)
        for patch in case['patches']:
            x,y,x2,y2=patch['model_box'];axes[1].add_patch(patches.Rectangle((x,y),14,14,fill=False,edgecolor='#fbe784',lw=1))
            txt=axes[1].text(x+7,y+7,str(patch['rank']),ha='center',va='center',color='white',fontsize=8)
            txt.set_path_effects([patheffects.withStroke(linewidth=1.5,foreground='black')])
        for ri,ax in enumerate(axes[2:]):
            eh=ax.imshow(entropies[ri].reshape(24,24),cmap='viridis',vmin=0,vmax=np.log(32064),interpolation='nearest')
            ax.set_title(['直接读出：缓存词表熵','Norm读出：缓存词表熵'][ri],fontsize=12)
        for ax in axes:ax.set_axis_off()
        cax=fig.add_axes([.52,.53,.008,.27]);fig.colorbar(im,cax=cax).set_label('注意力权重 / %',fontsize=10)
        cax=fig.add_axes([.935,.53,.008,.27]);fig.colorbar(eh,cax=cax).set_label('词表熵 / nats',fontsize=10)
        reasons='；'.join(('直接' if x['readout']=='direct' else 'Norm')+'：'+KINDS[x['criterion']] for x in case['selection_reasons'])
        fig.text(.03,.445,'筛选原因：'+reasons,fontsize=12)
        fig.text(.03,.414,f"输出熵 {s['output_entropy']:.4f}    直接：全图 {s['direct__full_mean']:.4f} / 80%选区 {s['direct__cumulative80__mean']:.4f}    Norm：全图 {s['rmsnorm__full_mean']:.4f} / 80%选区 {s['rmsnorm__cumulative80__mean']:.4f}",fontsize=12)
        data=[]
        for p in case['patches']:data.append([p['rank'],p['patch_index'],f"({p['row']}, {p['col']})",f"{100*p['raw_attention']:.3f}%",f"{100*p['visual_normalized_attention']:.2f}%",f"{p['direct_entropy_cached']:.4f}",f"{p['rmsnorm_entropy_cached']:.4f}",f"{100*p['padding_fraction']:.1f}%"])
        ax=fig.add_axes([.03,.13,.94,.25]);ax.axis('off');tab=ax.table(cellText=data,colLabels=['注意力排名','Patch编号','行/列（零基）','原注意力','视觉内占比','直接熵','Norm熵','补边占比'],cellLoc='center',bbox=[0,0,1,1]);table_style(tab,11)
        fig.text(.03,.082,'热图保留原完整序列归一化注意力，所有案例共用色标；补边也可被选择。具体Top-10词表见本案例的解码图或网页。',fontsize=11)
        fig.text(.03,.047,'低词表熵不自动代表可靠视觉证据；高注意力不代表因果贡献。题目标签保持原数据集判分，未据画面或熵改标。',fontsize=11,color='#555555')
        save(fig,d/'case_overview.png')
        decoded=read(d/'top10_decode.json')['decoded'];fig,axes=plt.subplots(4,2,figsize=(19,20))
        for j,(ax,patch) in enumerate(zip(axes.flat,case['patches'])):
            a=decoded['direct'][j];b=decoded['rmsnorm'][j];data=[]
            for x,y in zip(a['top10'],b['top10']):
                text=lambda z:z['token'].replace('▁','_').replace('\n','\\n')
                data.append([text(x),percent(x['probability']),text(y),percent(y['probability'])])
            ax.axis('off');ax.set_title(f"#{patch['rank']} · Patch{patch['patch_index']} ({patch['row']},{patch['col']})\n缓存熵：直接{patch['direct_entropy_cached']:.4f} / Norm{patch['rmsnorm_entropy_cached']:.4f}",fontsize=13,pad=10)
            tab=ax.table(cellText=data,colLabels=['直接读出词形','概率','Norm读出词形','概率'],cellLoc='center',bbox=[0,.02,1,.90],colWidths=[.34,.16,.34,.16]);table_style(tab,11)
        fig.suptitle(f'{ident}：Top-8注意力Patch的两种Top-10词表读出',fontsize=22)
        fig.tight_layout(rect=[.02,.045,.98,.95],h_pad=2.4,w_pad=2)
        fig.text(.03,.014,'Top-10为CPU FP32离线补充投影，按完整32064词表归一化；统计仍用原GPU FP16缓存熵。原始词形与完整概率保存在JSON/CSV。',fontsize=11)
        save(fig,d/'patch_top10.png')

def report(out):
    summary=read(out/'summary.json');cases=read(out/'cases.json');notes=read(out/'case_notes_zh.json') if (out/'case_notes_zh.json').exists() else {}
    h=lambda v:html.escape(str(v));parts=['<!doctype html><meta charset="utf-8"><title>E050错误案例分析</title><style>body{font:17px system-ui;max-width:1350px;margin:30px auto;color:#193447}img.figure{width:100%}table{border-collapse:collapse;width:100%;margin:15px 0}td,th{border:1px solid #ccdbe1;padding:8px}th{background:#edf3f6}section{border-top:3px solid #28818c;padding-top:20px;margin-top:35px}pre{white-space:pre-wrap;font:inherit;background:#f3f7f9;padding:12px}a{color:#176b86}.note{background:#fff5e8;padding:15px}</style>',
        '<h1>已有100题：分任务统计与错误案例分析</h1><p>仅分析E049已有回答、标签、隐藏态、熵与注意力；100题共同有效，无新生成、主干前向或训练。Top-10原缓存缺失，已从选中隐藏态做CPU FP32离线补充读出，原统计数值未覆盖。</p>',
        '<p class="note">低词表熵不等于可靠视觉证据；高注意力不等于因果贡献。相关性差异不证明独立预测增益。所有正确性仍按原数据集标准选项，未以案例解释改标。</p>',
        '<p><a href="README.md">分析结论与局限</a> · <a href="cache_inventory.json">缓存清单及缺失项</a> · <a href="config_frozen.json">固定分析规则</a> · <a href="task_auroc.csv">分任务AUROC</a> · <a href="correlations.csv">相关性CSV</a> · <a href="sample_scores_and_flags.csv">100题原分数及筛选标记</a> · <a href="case_selection_slots.csv">12个筛选位置</a> · <a href="patch_top10.csv">Patch Top-10 CSV</a></p>']
    for name in ['task_statistics_table.png','task_auroc.png','score_correlations.png','score_distributions.png']:parts.append(f'<img class="figure" src="{name}">')
    parts.append('<h2>固定规则得到的11个不同案例</h2><p>'+ ' · '.join(f'<a href="#{c["sample"]["id"]}">{c["sample"]["id"]}</a>' for c in cases)+'</p>')
    for case in cases:
        s=case['sample'];ident=s['id'];note=notes.get(ident,{})
        parts.append(f'<section id="{ident}"><h2>{ident} · {GROUPS[s["task"]]} · {"正确" if s["correct"] else "错误"}</h2><pre>{h(s["question_for_model"])}</pre>')
        parts.append(f'<p>中文问题：{h(note.get("question_zh",""))}</p><p>原模型输出：{h(s["generated_text"])}；对应内容：{h(s["model_answer"])}；标准答案：{h(s["reference_option"])} / {h(s["reference_answer"])}</p>')
        parts.append('<p>规则：'+h('；'.join(('直接' if r['readout']=='direct' else 'Norm')+' / '+KINDS[r['criterion']]+f"（全图百分位{100*r['full_percentile']:.1f}%，选区百分位{100*r['region_percentile']:.1f}%）" for r in case['selection_reasons']))+'</p>')
        parts.append(f'<img class="figure" src="cases/{ident}/case_overview.png">')
        if note.get('observation_zh'):parts.append('<p class="note">定性观察：'+h(note['observation_zh'])+'</p>')
        parts.append(f'<details><summary>展开Top-8 Patch的完整两种Top-10读出</summary><img class="figure" src="cases/{ident}/patch_top10.png"></details>')
        parts.append(f'<p><a href="cases/{ident}/case.json">原始案例JSON与空间坐标</a> · <a href="cases/{ident}/top10_decode.json">Top-10概率及精度差异JSON</a></p></section>')
    (out/'index.html').write_text('\n'.join(parts),encoding='utf-8')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output-dir',required=True,type=Path);a=p.parse_args()
    stats_plots(a.output_dir);case_plots(a.output_dir);report(a.output_dir)
