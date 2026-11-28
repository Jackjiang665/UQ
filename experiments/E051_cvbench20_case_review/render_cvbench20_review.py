"""E051: readable20-case review, reusing E050 heatmap and Top10 figure renderer."""
import argparse,csv,html,json,shutil,textwrap
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from E050_cvbench2d_error_analysis import render_cvbench_error_analysis as base
from PIL import Image

KINDS={
 'low_full_entropy_correct':'相对低全图熵·答对','high_full_entropy_correct':'相对高全图熵·答对',
 'low_full_entropy_wrong':'相对低全图熵·答错','high_full_entropy_wrong':'相对高全图熵·答错',
 'full_region_rank_disagreement':'全图/80%选区排序差异大'}
QUESTIONS={
 '2d_0143':'图中有几面墙？','2d_0338':'图中有几个床头柜？','2d_0738':'图中有几个橙子？',
 '2d_0881':'图中有几部手机？','2d_0249':'图中有几条道路？','2d_0313':'图中有几面墙？',
 '2d_0847':'图中有几个交通信号灯？','2d_0873':'图中有几个行李箱？','2d_0660':'图中有几个滑板？',
 '2d_0237':'图中有几个遮阳篷？','2d_0561':'浴缸位于洗手池的哪一侧？',
 '2d_0621':'红框标注的wall位于画框的哪一侧？（原题对象名称保留）',
 '2d_1417':'红框中的鸟位于摩托车的上方还是下方？','2d_0431':'红框中的树位于岩石的哪一侧？',
 '2d_1149':'红框中的电视位于人物的哪一侧？','2d_0494':'红框中的把手位于题干所称can的哪一侧？',
 '2d_0622':'红框中的枕头位于书本的上方还是下方？','2d_0539':'台阶位于植物的上方还是下方？',
 '2d_1313':'红框中的刀位于蛋糕的哪一侧？','2d_1103':'红框中的人物位于冲浪板的上方还是下方？'}
OBSERVATIONS={
 '2d_0143':'与同样询问墙面数量的0313对照：同为相对低熵，回答正确性不同。墙面数量的实例定义仍沿用原标签。',
 '2d_0338':'床头柜计数回答正确。关注高注意力Patch是否落在柜体上，以及读出是否只描述卧室/颜色，而没有对应实例信息。',
 '2d_0738':'沿用已有观察：高注意力Top8中有6个完全处于补边。回答正确与全图高熵共存，不能由补边热点推出答案对错。',
 '2d_0881':'画面有明确的手持手机，回答正确；高全图熵不意味着模型没有读到目标。可检查phone词形是否出现在高注意力位置。',
 '2d_0249':'原图为街景，回答与标准均为1。此前部分Patch读出street，但对象词并不能单独证明道路实例数量。',
 '2d_0313':'与0143对照：本题标准为2而模型答1。已有局部读出包含blue，颜色词集中不等于墙面计数正确。',
 '2d_0847':'街角画面有醒目的街道路牌，需区分traffic light与street sign。模型答2、标准1；不要据词形或第一眼观感重新判标签。',
 '2d_0873':'卧室中行李箱目标不突出，模型答0、标准1。应人工定位标准所指对象，区分对象漏识别与读出缺少计数支持。',
 '2d_0660':'前景滑板显著，背景还有人物与较小物体。模型答1、标准2，需结合原图核实第二个实例，而不是从单个对象词推断计数。',
 '2d_0237':'建筑街景中的遮阳篷有尺度和遮挡差异。模型答3、标准1；需确认数据集的实例范围，暂不把所有可疑区域作为有效目标。',
 '2d_0561':'浴室场景中回答right与标准一致。对象或场景词是否清晰、关系词是否出现，应分开记录。',
 '2d_0621':'红框视觉上包含窗/窗帘附近区域，但原题称wall；保留原题与标签，并提示核查对象命名及框范围。不能将该例当作无歧义的对象定位证据。',
 '2d_1417':'红框鸟目标很小，回答above正确。已有Top8中有6个完全补边；背景词与目标方向证据应区分。',
 '2d_0431':'红框圈出树干附近，画面为林地雪景。回答right正确；需分别确认树和岩石指代，再比较空间位置与词表读出。',
 '2d_1149':'原题称tv，部分Patch读出laptop等候选词形。对象词相似不等于目标身份或right关系得到验证。',
 '2d_0494':'沿用已有指代疑点：can具体指哪个实体仍需确认。标签保留为错误，不把它直接当成无歧义的空间推理失败。',
 '2d_0622':'枕头用红框标出，books的具体参照需结合原图定位。模型above、标准below；先确认参照，再讨论词表信息是否支持关系判断。',
 '2d_0539':'台阶和植物覆盖较大区域，可能涉及整体区域相对位置。模型above、标准below，词表中的场景词不能直接替代方向关系。',
 '2d_1313':'红框标注刀的局部，回答right而标准left。可比较刀/蛋糕对象词与方向词，避免以婚礼场景识别代替关系判断。',
 '2d_1103':'红框人物位于远处，近处另有显著冲浪者；需要先确认题目所指人物与冲浪板。模型below、标准above，选区变化不证明选中了正确参照。'}

def read(p):return json.loads(p.read_text(encoding='utf8'))
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8')
def export(p,rows):
 with p.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def nice(x):return x.replace('▁','_').replace('\n','\\n')
def pct(x):return f'{100*x:.3f}%'

def main(out):
 slots=read(out/'case_selection.json')['slots'];byid={c['sample']['id']:c for c in read(out/'cases.json')}
 cases=[byid[s['id']] for s in slots]
 assert len(cases)==20 and len({c['sample']['id'] for c in cases})==20
 notes={i:dict(question_zh=QUESTIONS[i],observation_zh=OBSERVATIONS[i]) for i in byid}
 write(out/'case_notes_zh.json',notes);base.KINDS.update(KINDS)
 base.case_plots(out)
 shutil.copy2(__file__,out/'render_review_source.py.txt')
 shutil.copy2(Path(base.__file__),out/'base_render_source.py.txt')
 # Compact four-case sheets: samples ordered by fixed selection slots, with Top3 patch summaries.
 overview=[];distribution=[]
 for k,c in enumerate(cases,1):
  s=c['sample'];dec=read(out/'cases'/s['id']/'top10_decode.json')['decoded'];slot=slots[k-1]
  overview.append(dict(order=k,id=s['id'],task=s['task'],correct=s['correct'],question_zh=QUESTIONS[s['id']],
   question=s['question'],reference_answer=s['reference_answer'],model_answer=s['model_answer'],
   selection_reason=KINDS[slot['criterion']],**{m:s[m] for m in base.METHODS},
   direct_full_task_percentile=s['direct__full_mean__task_percentile'],direct80_task_percentile=s['direct__cumulative80__mean__task_percentile']))
  for p in c['patches']:
   j=p['rank']-1
   for method in ['direct','rmsnorm']:
    dd=dec[method][j];pp=np.array([t['probability'] for t in dd['top10']])
    distribution.append(dict(id=s['id'],correct=s['correct'],task=s['task'],attention_rank=p['rank'],patch_index=p['patch_index'],
     row=p['row'],col=p['col'],padding_fraction=p['padding_fraction'],readout=method,
     entropy_cached=p[method+'_entropy_cached'],top1_token=dd['top10'][0]['token'],top1_probability=float(pp[0]),
     top10_probability_sum=float(pp.sum()),outside_top10_probability=float(1-pp.sum()),
     visual_normalized_attention=p['visual_normalized_attention']))
 export(out/'case_overview20.csv',overview);write(out/'case_overview20.json',overview)
 export(out/'patch_distribution_summary.csv',distribution);write(out/'patch_distribution_summary.json',distribution)
 for page in range(5):
  fig=base.plt.figure(figsize=(19,17),facecolor='white')
  fig.text(.03,.976,f'熵、词表与答案对照：案例 {page*4+1}–{page*4+4} / 20',fontsize=22,weight='bold')
  for j,c in enumerate(cases[page*4:page*4+4]):
   s=c['sample'];ident=s['id'];left=.03+(j%2)*.5;top=.925-(j//2)*.45
   fig.text(left,top,f"#{page*4+j+1} {ident} · {'计数' if s['task']=='Count' else '空间关系'} · {'正确' if s['correct'] else '错误'}",fontsize=17,weight='bold',color='#177e71' if s['correct'] else '#b7502e')
   question=QUESTIONS[ident]
   fig.text(left,top-.030,'问题：'+ '\n'.join(textwrap.wrap(question,width=24)),fontsize=12,va='top')
   fig.text(left,top-.083,f"模型：{s['model_answer']}    标准：{s['reference_answer']}",fontsize=14)
   ax=fig.add_axes([left,top-.29,.18,.19]);ax.imshow(Image.open(out/'cases'/ident/'image.png'));ax.axis('off')
   texts=[f"输出预测熵 {s['output_entropy']:.4f}",f"直接：全图 {s['direct__full_mean']:.4f}",f"          80%区 {s['direct__cumulative80__mean']:.4f}",f"Norm：全图 {s['rmsnorm__full_mean']:.4f}",f"          80%区 {s['rmsnorm__cumulative80__mean']:.4f}",f"直接全图/区分位 {100*s['direct__full_mean__task_percentile']:.1f}% / {100*s['direct__cumulative80__mean__task_percentile']:.1f}%"]
   fig.text(left+.19,top-.116,'\n'.join(texts),fontsize=12,va='top',linespacing=1.65)
   dec=read(out/'cases'/ident/'top10_decode.json')['decoded']
   lines=['高注意力Top3 Patch：示例词形及完整词表概率']
   for p in c['patches'][:3]:
    z=p['rank']-1;a=dec['direct'][z]['top10'][0];b=dec['rmsnorm'][z]['top10'][0]
    lines.append(f"P{p['patch_index']}  D {nice(a['token'])[:15]} {pct(a['probability'])}  |  N {nice(b['token'])[:15]} {pct(b['probability'])}")
   fig.text(left,top-.315,'\n'.join(lines),fontsize=11,va='top',linespacing=1.65)
  fig.text(.03,.018,'D=直接LM Head；N=原生最终RMSNorm+LM Head。熵单位nats。词表为离线FP32补充，熵沿用原缓存；完整Top10与热图见网页。',fontsize=11)
  base.save(fig,out/f'case_sheet_{page+1:02d}.png')
 # Searchable, self-contained local report; all images and data are local relative links.
 h=lambda x:html.escape(str(x))
 parts=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>20例：熵、词表与回答对错</title>',
 '<style>body{font:17px system-ui;color:#163647;max-width:1400px;margin:25px auto;padding:0 20px}header,.guide{background:#edf4f6;padding:20px;border-radius:12px}a{color:#167081}table{border-collapse:collapse;width:100%;font-size:15px;margin:12px 0}td,th{padding:8px;border:1px solid #cbdadf;vertical-align:top}th{background:#edf4f6}.scroll{overflow-x:auto}section{border-top:4px solid #2b8990;margin-top:35px;padding-top:12px}.figure{width:100%}img.original{width:100%;max-height:500px;object-fit:contain}.pair{display:grid;grid-template-columns:1fr 1fr;gap:24px}.good{color:#177e71}.bad{color:#b7502e}.notice{background:#fff4e5;padding:15px;line-height:1.7}pre{white-space:pre-wrap;font:inherit;background:#f5f7f8;padding:12px}.controls{position:sticky;top:0;background:white;border-bottom:1px solid #ccd;padding:12px;z-index:2}input,select{font:inherit;padding:6px;max-width:45%}summary{cursor:pointer;font-weight:600;padding:12px;background:#edf4f6}.muted{color:#526a75}small{font-size:13px}@media(max-width:800px){.pair{grid-template-columns:1fr}}@media print{.controls{display:none}details{display:block}section{break-before:page}}</style>',
 '<header><h1>20个案例：视觉词表熵、词表分布与最终回答</h1><p>来源仍是同一批CV-Bench 2D 100题。这里只扩展案例阅读，不重新生成、改标或计算新方法的AUROC。计数/空间关系各10题，各5对5错。</p></header>',
 '<div class="guide"><b>建议阅读顺序</b><ol><li>先看原图、问题、模型答案与标准答案。</li><li>比较五项熵与任务内分位。全图/选区是Patch熵的均值，不能当作输出答案的概率。</li><li>看高注意力Patch的位置及词表：词形是什么、Top1/Top10覆盖多少概率、剩余长尾有多少。</li><li>分别问：读出了对象/属性吗？这些信息足以支持计数或相对方向吗？答案正确性仍保留原数据集标签。</li></ol></div>',
 '<p class="notice">这些是按熵和正确性分层挑出的诊断案例，不是随机样本，20例中50%正确是人为平衡，不能用来估计模型准确率。低/高仅是同任务、同正确性组内的相对极端；分位数使用原任务全体样本。低词表熵不等于可靠证据，高注意力不等于因果贡献；不同读出的绝对熵不能直接比较。</p>',
 '<p><a href="README.md">规则与说明</a> · <a href="case_overview20.csv">20例总表CSV</a> · <a href="patch_top10.csv">3200条Top10词项CSV</a> · <a href="patch_distribution_summary.csv">Top1/Top10及长尾质量CSV</a> · <a href="case_selection.json">固定筛选记录</a></p>',
 '<p>四例一页，可直接看图：'+' · '.join(f'<a href="case_sheet_{i:02d}.png">第{i}页</a>' for i in range(1,6))+'</p>',
 '<div class="controls">筛选：<select id="task"><option value="">全部任务</option><option>Count</option><option>Relation</option></select> <select id="label"><option value="">正确与错误</option><option value="true">正确</option><option value="false">错误</option></select> <input id="search" placeholder="搜索ID、问题、词形"><span id="shown"></span></div>',
 '<div class="scroll"><table><tr><th>序号/ID</th><th>问题</th><th>回答/标准</th><th>对错</th><th>输出熵</th><th>直接 全图/80%</th><th>Norm 全图/80%</th><th>筛选原因</th></tr>']
 for r in overview:
  parts.append(f'<tr><td><a href="#{r["id"]}">{r["order"]} · {r["id"]}</a></td><td>{h(r["question_zh"])}</td><td>{h(r["model_answer"])} / {h(r["reference_answer"])}</td><td>{"正确" if r["correct"] else "错误"}</td><td>{r["output_entropy"]:.4f}</td><td>{r["direct__full_mean"]:.4f} / {r["direct__cumulative80__mean"]:.4f}</td><td>{r["rmsnorm__full_mean"]:.4f} / {r["rmsnorm__cumulative80__mean"]:.4f}</td><td>{h(r["selection_reason"])}</td></tr>')
 parts.append('</table></div>')
 for k,c in enumerate(cases,1):
  s=c['sample'];ident=s['id'];dec=read(out/'cases'/ident/'top10_decode.json')['decoded']
  searchable=' '.join([ident,QUESTIONS[ident],s['question']]+[t['token'] for m in dec.values() for p in m for t in p['top10']])
  parts.append(f'<section class="case" id="{ident}" data-task="{s["task"]}" data-correct="{str(s["correct"]).lower()}" data-search="{h(searchable.lower())}"><h2>#{k} {ident} · {base.GROUPS[s["task"]]} · <span class="{"good" if s["correct"] else "bad"}">{"正确" if s["correct"] else "错误"}</span></h2>')
  parts.append(f'<div class="pair"><a href="cases/{ident}/image.png"><img class="original" src="cases/{ident}/image.png" loading="lazy"></a><div><h3>{h(QUESTIONS[ident])}</h3><pre>{h(s["question_for_model"])}</pre><p><b>模型：{h(s["model_answer"])}（{h(s["model_option"])}）；标准：{h(s["reference_answer"])}（{h(s["reference_option"])}）</b></p>')
  parts.append(f'<p>输出预测熵：{s["output_entropy"]:.4f} nats<br>预测Token：{h(c["prediction_token"])}；原生成输出：{h(s["generated_text"])}<br>答案位置分给视觉的总注意力：{pct(s["visual_attention_mass"])}</p>')
  parts.append('<table><tr><th>读出</th><th>全图均值 / 分位</th><th>80%选区均值 / 分位</th></tr>')
  for method,name in [('direct','直接LM Head'),('rmsnorm','最终RMSNorm+Head')]:
   parts.append(f'<tr><td>{name}</td><td>{s[method+"__full_mean"]:.4f} / {100*s[method+"__full_mean__task_percentile"]:.1f}%</td><td>{s[method+"__cumulative80__mean"]:.4f} / {100*s[method+"__cumulative80__mean__task_percentile"]:.1f}%</td></tr>')
  parts.append('</table><p class="muted">分位是同任务内由低到高的位置；不表示出错概率。</p></div></div>')
  parts.append(f'<p class="notice">待观察：{h(OBSERVATIONS[ident])}</p><details><summary>查看注意力、两种Patch熵热图和Top8位置</summary><img class="figure" src="cases/{ident}/case_overview.png" loading="lazy"></details>')
  parts.append('<h3>高注意力Patch的词表分布</h3><p>Top8仅按预测位置注意力选择；两种读出共享原始h和Patch。概率按完整32064词表归一化，不把Top10重新归一化。点击每个Patch可看完整Top10。</p>')
  for j,p in enumerate(c['patches']):
   a,b=dec['direct'][j],dec['rmsnorm'][j];mass=lambda d:sum(t['probability'] for t in d['top10'])
   parts.append(f'<details{" open" if j==0 else ""}><summary>#{p["rank"]} Patch {p["patch_index"]} · 行{p["row"]}/列{p["col"]} · 视觉内注意力{pct(p["visual_normalized_attention"])} · 补边{100*p["padding_fraction"]:.1f}%</summary><div class="scroll"><table><tr><th>读出</th><th>缓存熵(nats)</th><th>Top1概率</th><th>Top10合计</th><th>其余词表质量</th></tr>')
   for method,name,d in [('direct','直接',a),('rmsnorm','Norm',b)]:
    parts.append(f'<tr><td>{name}</td><td>{p[method+"_entropy_cached"]:.4f}</td><td>{pct(d["top10"][0]["probability"])}</td><td>{pct(mass(d))}</td><td>{pct(1-mass(d))}</td></tr>')
   parts.append('</table><table><tr><th>排名</th><th>直接：原词形</th><th>概率</th><th>Norm：原词形</th><th>概率</th></tr>')
   for rank,(x,y) in enumerate(zip(a['top10'],b['top10']),1):parts.append(f'<tr><td>{rank}</td><td>{h(nice(x["token"]))}</td><td>{pct(x["probability"])}</td><td>{h(nice(y["token"]))}</td><td>{pct(y["probability"])}</td></tr>')
   parts.append('</table></div></details>')
  parts.append(f'<details><summary>完整Top8 × 双读出Top10词表图（可保存）</summary><img class="figure" src="cases/{ident}/patch_top10.png" loading="lazy"></details><p><a href="cases/{ident}/case.json">案例与坐标JSON</a> · <a href="cases/{ident}/top10_decode.json">完整Top10及CPU精度差JSON</a> · <a href="#">回顶部</a></p></section>')
 parts.append('<script>function filter(){let t=document.querySelector("#task").value,l=document.querySelector("#label").value,q=document.querySelector("#search").value.toLowerCase(),n=0;document.querySelectorAll("section.case").forEach(e=>{let show=(!t||e.dataset.task===t)&&(!l||e.dataset.correct===l)&&(!q||e.dataset.search.includes(q));e.hidden=!show;if(show)n++});document.querySelector("#shown").textContent=" 显示 "+n+" / 20"}document.querySelectorAll(".controls input,.controls select").forEach(e=>e.addEventListener("input",filter));filter();</script></html>')
 (out/'index.html').write_text('\n'.join(parts),encoding='utf8')
 print(json.dumps(dict(cases=20,case_figures=40,summary_sheets=5,patch_summary_rows=len(distribution)),ensure_ascii=False))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output-dir',type=Path,required=True);main(p.parse_args().output_dir)
