"""Make the two-page Chinese ImageNet-R results sheet after independent verification."""
from pathlib import Path
import csv
import json
import math
from datetime import datetime
if __name__ == '__main__':
    from cas_r_logging import keep_worker_logs
    keep_worker_logs()
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor as color
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.pagesizes import A4
import os

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'output'/'cas_imagenet_r'
PDF=ROOT/'output'/'pdf'/'ImageNet-R_CAS_TPT_实验结果.pdf'
W,H=A4
L=38
R=W-L
NAVY='#122E47'
INK='#182B3D'
MUTED='#466074'
TEAL='#006F63'
OCHRE='#AE501D'
STRIPE='#F2F6F8'
LIGHT='#E1F3EE'
LINE='#CBD7DF'
WHITE='#FFFFFF'
COLORS={'CAS':TEAL,'Energy':'#5B69A5','MCM':'#B76227','Random':'#8696A4'}
B=[10,30,50,70]
MODELS=['ViT-B/16','RN50']

def load(name):
    with (OUT/name).open('r',encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

src=load('ImageNet-R_CAS_Top1.csv')
report=json.loads((OUT/'verification.json').read_text(encoding='utf8'))
assert report['validated_budget_points']==32 and len(src)==36
runs=report['runs']
assert all(z['complete'] and z['done']==30000 for z in runs)
metrics={(r['model'],r['strategy']):r for r in load('selector_metrics.csv')}
data={(r['model'],r['strategy'],int(r['budget_pct'])):r for r in src}
def record(m,b,s='CAS'):
    return data[m,('Zero-shot CLIP' if b==0 else 'Full TPT' if b==100 else s),b]
def acc(m,b,s='CAS'): return float(record(m,b,s)['top1_pct'])
def diff(m,b): return float(record(m,b)['delta_full_pp'])
def best(m): return [b for b in B if acc(m,b)==max(acc(m,x) for x in B)]
def fmt(v): return f'{v:.2f}%'
def delta(v): return f'{v:+.2f}' if abs(v)>=.005 else '0.00'
def short(m): return m if m=='RN50' else 'ViT-B/16'

for n,f in [('cn','Deng.ttf'),('cb','Dengb.ttf'),('en','arial.ttf'),('eb','arialbd.ttf')]:
    fm.registerFont(TTFont(n,str(Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'/f)))
PDF.parent.mkdir(parents=True,exist_ok=True)
TEMP=ROOT/'tmp'/'pdfs'/'ImageNet-R_CAS_TPT_check.pdf'
TEMP.parent.mkdir(parents=True,exist_ok=True)
c=Canvas(str(TEMP),pagesize=A4,pageCompression=1)
c.setTitle('ImageNet-R 选择性适应实验结果 | CAS + TPT')
c.setAuthor('ImageNet-R 实验记录')
def text(x,y,txt,size=10,font='cn',fill=INK,align='left',width=None):
    if width is not None and fm.stringWidth(txt,font,size)>width:
        size*=width/fm.stringWidth(txt,font,size)
    c.setFillColor(color(fill));c.setFont(font,size)
    {'left':c.drawString,'right':c.drawRightString,'center':c.drawCentredString}[align](x,H-y,txt)
def rect(x,y,w,h,fill):
    c.setFillColor(color(fill));c.rect(x,H-y-h,w,h,fill=1,stroke=0)
def line(x1,y1,x2,y2,fill=LINE,weight=.6):
    c.setLineWidth(weight);c.setStrokeColor(color(fill));c.line(x1,H-y1,x2,H-y2)
def dot(x,y,r,fill):
    c.setFillColor(color(fill));c.circle(x,H-y,r,fill=1,stroke=0)
def link(x,y,label,url,width=230):
    text(x,y,label,9.2,'cb',TEAL,width=width)
    c.linkURL(url,(x,H-y-3,x+min(width,fm.stringWidth(label,'cb',9.2)),H-y+10),relative=0)
def shell(page,title,sub):
    text(L,36,'IMAGENET-R    /    CLIP',9,'eb',TEAL)
    text(R,36,'选择性适应实验    /    '+str(page)+'  /  2',9,'cb',MUTED,'right')
    line(L,47,R,47,NAVY,1.25)
    text(L,84,title,23,'cb',NAVY)
    text(L,107,sub,10.8,'cn',MUTED,width=R-L)
    line(L,789,R,789,LINE,.7)
    text(L,808,'ImageNet-R    /    30,000 张图片    /    200 类    /    seed 1',9,'cn',MUTED)
    text(R,808,runs[-1]['updated'][:10]+'     ·     RTX 4060 Laptop GPU',8.8,'en',MUTED,'right')
def table(y,head,rows,edges,emph=(),hl=(),height=27,hs=9.7,sz=10.5):
    rect(L,y,R-L,height,NAVY)
    for i,t in enumerate(head):
        x=L+10 if i==0 else edges[i]-9
        text(x,y+height*.65,t,hs,'cb',WHITE,'left' if i==0 else 'right',edges[i]-(L if i==0 else edges[i-1])-14)
    for j,row in enumerate(rows):
        top=y+(j+1)*height
        if j in hl: rect(L,top,R-L,height,LIGHT)
        elif j%2==0: rect(L,top,R-L,height,STRIPE)
        for i,v in enumerate(row):
            x=L+10 if i==0 else edges[i]-9
            bold= (j in hl or (j,i) in emph)
            text(x,top+height*.65,v,sz,('cb' if bold else 'cn') if i==0 else ('eb' if bold else 'en'),
                TEAL if bold else INK,'left' if i==0 else 'right',edges[i]-(L if i==0 else edges[i-1])-14)
    line(L,y+height*(len(rows)+1),R,y+height*(len(rows)+1))
def sect(y,label):text(L,y,label,14,'cb',NAVY)

def graph(m,xx,y,w,h):
    scores=[acc(m,b,s) for s in COLORS for b in B]
    mn=math.floor(min(scores)-.15)
    mx=math.ceil(max(scores)+.15)
    step=1 if mx-mn<=4 else 2
    mx=mn+math.ceil((mx-mn)/step)*step
    text(xx,y,m+'    ·    Top-1 (%)',10.3,'eb',NAVY)
    x0=xx+24
    y0=y+16
    def X(b): return x0+(w-39)*(b-10)/60
    def Y(v): return y0+h*(mx-v)/(mx-mn)
    for k in range(mn,mx+1,step):
        text(x0-7,Y(k)+3,str(k),8.7,'en',MUTED,'right')
        line(x0,Y(k),X(70),Y(k),LINE,.45)
    for b in B: text(X(b),y0+h+15,str(b)+'%',8.7,'en',MUTED,'center')
    for s in ['Random','Energy','MCM','CAS']:
        pts=[(X(b),Y(acc(m,b,s))) for b in B]
        if s=='Random': c.setDash([3,2])
        for p,q in zip(pts,pts[1:]):line(*p,*q,COLORS[s],2 if s=='CAS' else 1.15)
        c.setDash()
        for p in pts:dot(*p,2.6 if s=='CAS' else 1.65,COLORS[s])

def main_page():
    shell(1,'ImageNet-R 上的 CAS + TPT 实验结果','CAS 根据多视图预测的一致性选择图片，TPT 更新提示词。每档均在全部 30,000 张图片上统计 Top-1。')
    sect(143,'四档适应预算下的 Top-1 准确率')
    labels=['0%   零样本','10%','30%','50%','70%','100%   全量 TPT']
    rows=[]; emph=[]
    for j,b in enumerate([0,*B,100]):
        row=[labels[j],f'{300*b:,}']
        for q,m in enumerate(MODELS):
            row += [fmt(acc(m,b)),delta(diff(m,b)) if b!=100 else '0.00']
            if b in best(m): emph.append((j,2+q*2))
        rows.append(row)
    table(157,['适应预算','分配张数','ViT-B/16','较全量 Δ','RN50','较全量 Δ'],rows,
          [148,220,309,384,474,R],emph=emph,height=27.5,sz=10.8)
    text(L,368,'Δ 为相对各自全量 TPT 的变化，单位为百分点。绿色粗体标出四档预算中的最高值。',9.4,'cn',MUTED)
    rect(L,386,R-L,75,LIGHT)
    rect(L,386,3,75,TEAL)
    for j,m in enumerate(MODELS):
        b=best(m)[0]; r=record(m,b)
        label='、'.join(str(v)+'%' for v in best(m))
        msg=f"{m} 在 {label} 预算下达到 {fmt(acc(m,b))}，答对 {int(r['correct']):,} 张，相对全量 TPT 变化 {delta(diff(m,b))} 个百分点。"
        text(L+14,413+j*27,msg,11.1,'cb',TEAL,width=R-L-26)
    sect(498,'相同预算下的四种选择策略')
    for x,s in zip([312,372,438,500],['CAS','Energy','MCM','Random']):
        dot(x,494,2.8,COLORS[s])
        text(x+7,497,s,8.8,'en',MUTED)
    graph(MODELS[0],L,531,244,117)
    graph(MODELS[1],310,531,244,117)
    text(L,708,'横轴表示分配给 TPT 的图片比例。两幅图采用不同纵轴范围，折线连接四个实测点。',9.5,'cn',MUTED)
    text(L,737,'预算如何计算',11,'cb',NAVY)
    text(L,757,'以 10% 为例，将 CAS 分数最低的 3,000 张交给 TPT，其余 27,000 张使用零样本预测。',10,'cn',INK)
    text(L,773,'每张图片的适应前后预测仅计算一次，再离线组合各档结果。预算比例不等于实际运行时间占比。',10,'cn',INK)
    c.showPage()

def detail_page():
    shell(2,'选择策略对照与实验设置','同一架构内，四种选择策略共享每张图片的增强视图和适应前后预测，只有排序指标不同。')
    for i,m in enumerate(MODELS):
        top=143+i*178
        sect(top,'CLIP '+m)
        rows=[]
        for s in ['CAS','Random','Energy','MCM']:
            q=metrics[m,s]
            rows.append([s]+[fmt(acc(m,b,s)) for b in B]+[f"{float(q['auc_pct']):.2f}",f"{float(q['aep_pct']):.2f}"])
        table(top+11,['选择策略','10%','30%','50%','70%','AUC','AEP'],rows,
             [132,205,278,351,424,488,R],hl=[0],height=26.5)
    text(L,486,'四个预算列均为 Top-1。AUC 表示区分适应是否有益的能力，AEP 为按论文三角先验加权的准确率。',9.5,'cn',MUTED,width=R-L)
    text(L,502,'AUC 和 AEP 均以百分制列出，用于与论文表 1 和表 8 对照。AEP 按作者实现使用 21 个跳过比例。',9.5,'cn',MUTED,width=R-L)
    sect(530,'复现设置与核验')
    times=[f"{r['elapsed_seconds']/60:.1f}" for r in runs]
    size=max(r['peak_allocated_gib'] for r in runs)
    elapsed=sum(r['elapsed_seconds'] for r in runs)
    replay_file=ROOT/'results'/'cas_imagenet_r'/'amp_sensitivity.csv'
    sensitivity='原始结果保留被跳过更新的图片，按实际输出计算准确率。'
    if replay_file.exists():
        with replay_file.open('r',encoding='utf8',newline='') as f:
            replay=list(csv.DictReader(f))
        if len(replay)==10:
            peak=max(abs(float(r['delta_pp'])) for r in replay if r['budget_pct']!='100')
            sensitivity=f'降低梯度缩放倍数补算后，八个 CAS 结果最多变化 {peak:.4f} 个百分点。主表沿用原始结果。'
    copy=[
      ('图像与文本','按公开代码的 ImageNet-R 分支，1 个中心裁剪加 63 个随机缩放裁剪与水平翻转视图，分辨率为 224 × 224。',
       '该分支关闭额外的 AugMix 操作。初始提示词为 “a photo of a”，每张图从初始状态独立更新。'),
      ('更新与排序','取预测熵最低的 6 个视图，执行一步 AdamW，学习率 0.005，仅训练四个上下文词向量。',
       '按作者脚本对分数降序排列，优先跳过高分样本。同分沿用 NumPy 1.24.3 的排序顺序。'),
      ('结果核验','已逐张核对原始归档、文件顺序及标签。32 个预算点均用官方函数与独立计数交叉核验。',
       '仅运行一个随机种子，Random 排序沿用作者的固定种子 0。小幅差异需多种子实验确认。'),
      ('数值复核',f"原始运行中，混合精度保护在 ViT-B/16 和 RN50 上分别跳过 {runs[0]['amp_skips']} 次和 {runs[1]['amp_skips']} 次参数更新。所有图片均计入。",
       sensitivity),
      ('本机耗时',f'ViT-B/16 耗时 {times[0]} 分钟，RN50 耗时 {times[1]} 分钟。两项合计 {elapsed/3600:.2f} 小时，峰值显存分配 {size:.2f} GiB。',
       '计时覆盖完整测试循环，含逐图预测、评分与检查点保存，不含下载、模型启动与报告生成。')]
    for i,(lbl,a,b) in enumerate(copy):
        y=552+41*i
        text(L,y,lbl,10,'cb',TEAL)
        text(L+71,y,a,9.65,'cn',INK,width=R-L-71)
        text(L+71,y+16,b,9.65,'cn',INK,width=R-L-71)
    line(L,741,R,741)
    text(L,759,'Jiang et al. (2026)   /   To Adapt or Not to Adapt? Selective Adaptation for Vision-Language Models',9,'en',NAVY)
    link(L,776,'论文与算法 1','https://arxiv.org/abs/2609.08367')
    gh='https://github.com/sirujiang/selective-adaptation/'
    link(L+119,776,'官方代码  370f4e4',gh+'tree/'+report['commit'])
    link(L+270,776,'预算评测函数',gh+'blob/'+report['commit']+'/utils/metric.py')
    link(L+408,776,'ImageNet-R 数据','https://github.com/hendrycks/imagenet-r')
    c.showPage()

main_page()
detail_page()
c.save()
# Verify the two pages and all formatted values before publishing the file.
from pypdf import PdfReader
from collections import Counter
import re
import io
doc=PdfReader(io.BytesIO(TEMP.read_bytes()))
assert len(doc.pages)==2
page1,page2=[p.extract_text() for p in doc.pages]
assert 'ImageNet-R' in page1 and '选择策略对照' in page2
for text,subset in [(page1,[r for r in src if r['strategy'] in ('CAS','Zero-shot CLIP','Full TPT')]),(page2,[r for r in src if r['strategy'] in COLORS])]:
    shown=Counter(re.findall(r'\d+\.\d\d%',text))
    expected=Counter(fmt(float(r['top1_pct'])) for r in subset)
    if expected-shown: raise ValueError('PDF check failed: '+repr(expected-shown))
TEMP.replace(PDF)
print(PDF)
