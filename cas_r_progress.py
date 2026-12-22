"""Publish a Chinese PDF and plain-text progress report from the ImageNet-R supervisor."""
import csv
import io
import json
import os
from pathlib import Path
import sys
import time
import traceback
from datetime import datetime
from functools import lru_cache

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'output' / 'cas_imagenet_r'
RUN = ROOT / 'results' / 'cas_imagenet_r'
NAME = 'ImageNet-R_实验进度'
TEXT = OUT / (NAME + '.txt')
PDF = ROOT / 'output' / 'pdf' / (NAME + '.pdf')
LABELS = {'ViT-B-16':'ViT-B/16', 'RN50':'ResNet-50（RN50）'}
BUDGETS = (10, 30, 50, 70)
N = 30000
FINAL = ('error', 'complete', 'warning')

def duration(seconds):
    if seconds < 60:
        return '不到 1 分钟'
    h, m = divmod(round(seconds/60), 60)
    return ' '.join(s for s in [f'{h} 小时' if h else '', f'{m} 分钟' if m else ''] if s)

def checked_scores(key, progress):
    path = RUN / key / 'top1.csv'
    if not progress.get('complete') or progress.get('done') != N or not path.is_file():
        return []
    with path.open(encoding='utf-8-sig', newline='') as f:
        values = {int(r['budget_pct']): float(r['top1_pct']) for r in csv.DictReader(f)
                  if r['strategy']=='CAS' and r['dataset']=='ImageNet-R' and int(r['n'])==N}
    return [f'{values[b]:.2f}%' for b in BUDGETS] if set(values)==set(BUDGETS) else []

def describe(state):
    models = []
    for key, name in LABELS.items():
        p = state['models'].get(key) or {}
        count = p.get('done', 0)
        elapsed = p.get('elapsed_seconds', 0)
        if not 0 <= count <= N or p.get('total', N) != N:
            raise ValueError('Unexpected model count')
        scores = checked_scores(key, p)
        if scores:
            tag, note = '已核验', '评测用时 ' + duration(elapsed)
        elif state['phase']=='error' and (state.get('active')==key or count):
            tag, note = '已中断', '已保留最近一次保存的进度。'
        elif count == N:
            tag, note = '评测完成', '正在核验全部图片的预测结果。'
        elif state['phase']=='inference' and state['active']==key:
            tag = '进行中'
            note = '正在准备模型。' if not count else '已用 ' + duration(elapsed)
            if count >= 50:
                note += '    ·    本模型预计还需 ' + duration((N-count)*elapsed/count)
        elif count:
            tag, note = '待继续', '已用 ' + duration(elapsed)
        else:
            tag = '排队中'
            note = ('ViT-B/16 核验完成后自动开始。' if key=='RN50' else '数据准备完成后开始。')
        models.append(dict(name=name, tag=tag, count=count, ratio=count/N, note=note, scores=scores))
    total = sum(m['count'] for m in models)
    stage = state['stage'].replace('RN50', 'ResNet-50')
    stamp = datetime.fromisoformat(state['updated']).strftime('%Y-%m-%d %H:%M:%S')
    return dict(stamp=stamp, stage=stage, models=models, total=total, ratio=total/(2*N),
                detail=state.get('detail',''), final=state['phase'] in FINAL)

def text_version(d):
    lines = ['ImageNet-R 实验进度', f"更新于 {d['stamp']}（本机时间）", '',
             d['stage'], f"总进度 {d['ratio']:.2%}    已完成 {d['total']:,} / 60,000 次",
             '共 30,000 张图片，每个模型各测一遍。']
    for m in d['models']:
        lines += ['', f"{m['name']}    {m['tag']}",
                  f"已完成 {m['count']:,} / 30,000 张    {m['ratio']:.2%}", m['note']]
    lines += ['', 'CAS + TPT 适应预算', '10%、30%、50%、70%，每个模型分别适应 3,000、9,000、15,000、21,000 张图片。']
    for m in d['models']:
        if m['scores']:
            lines += ['', m['name']+' 的 Top-1 准确率']
            lines.extend(f'  {b}% 预算    {v}' for b,v in zip(BUDGETS, m['scores']))
    if any(not m['scores'] for m in d['models']):
        lines += ['各模型的 Top-1 准确率会在该模型全量核验后显示。']
    if d['detail']:
        lines += ['', d['detail']]
    if not d['final']:
        lines += ['', '每 50 张保存一次评测进度。重新打开文件可查看最新记录。']
    return ('\r\n'.join(lines)+'\r\n').encode('utf-8-sig')

@lru_cache(maxsize=1)
def register_fonts():
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    folder = Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'
    for key, f in [('reg','Deng.ttf'),('bold','Dengb.ttf'),('number','arialbd.ttf')]:
        pdfmetrics.registerFont(TTFont('rpt-'+key, str(folder/f)))

def pdf_version(d):
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.colors import HexColor
    from reportlab.pdfbase.pdfmetrics import stringWidth
    register_fonts()
    buf = io.BytesIO()
    c = Canvas(buf, pagesize=A4, pageCompression=1)
    c.setTitle('ImageNet-R 实验进度')
    c.setAuthor('CLIP 实验记录')
    W, H = A4
    L, R = 39, W-39
    ink, gray, teal = '#132F47', '#415F72', '#006D60'
    light, track, faded = '#E6F5F1', '#DDE8ED', '#F2F6F8'
    def text(x,y,msg,size=12,font='reg',color=ink,align='left',width=None):
        name='rpt-'+font
        if width:
            size = min(size, size*width/max(1,stringWidth(msg,name,size)))
        c.setFillColor(HexColor(color))
        c.setFont(name,size)
        {'left':c.drawString,'right':c.drawRightString,'center':c.drawCentredString}[align](x,H-y,msg)
    def rect(x,y,w,h,color):
        c.setFillColor(HexColor(color))
        c.rect(x,H-y-h,w,h,fill=1,stroke=0)
    def bar(y,frac):
        rect(L,y,R-L,8,track)
        if frac: rect(L,y,(R-L)*frac,8,teal)

    text(L,41,'CLIP    /    CAS + TPT',11,'number',teal)
    text(R,41,f"更新于 {d['stamp']}（本机时间）",10.7,'reg',gray,'right')
    rect(L,53,R-L,1.4,ink)
    text(L,96,'ImageNet-R 实验进度',26,'bold')
    text(R,94,d['stage'],12,'bold',teal,'right',245)
    rect(L,119,R-L,114,light)
    text(L+18,146,'总进度',12,'bold',teal)
    text(L+17,184,f"{d['ratio']:.2%}",32,'number',teal)
    text(R-18,181,f"已完成 {d['total']:,} / 60,000 次",16,'bold',ink,'right')
    text(L+18,214,'共 30,000 张图片，涵盖 200 个类别。每个模型各测一遍。',11.5,'reg',gray)
    for i,m in enumerate(d['models']):
        y=276+i*130
        text(L,y,m['name'],17,'bold')
        text(R,y,m['tag'],13,'bold',teal if m['tag'] in ('已核验','进行中') else gray,'right')
        bar(y+14,m['ratio'])
        text(L,y+48,f"{m['count']:,} / 30,000 张",14,'bold')
        text(R,y+48,f"{m['ratio']:.2%}",15,'number',ink,'right')
        text(L,y+73,m['note'],12,'reg',gray)
    rect(L,505,R-L,1,track)
    text(L,542,'CAS + TPT 适应预算',16,'bold')
    text(R,541,'Top-1 准确率',11.5,'bold',gray,'right')
    xs = [L+181+91*i for i in range(4)]
    for i,(label,values) in enumerate([
            ('预算比例',[f'{b}%' for b in BUDGETS]),
            ('每个模型适应张数',[f'{N*b//100:,}' for b in BUDGETS]),
            ('ViT-B/16',d['models'][0]['scores']),
            ('ResNet-50',d['models'][1]['scores'])]):
        y=562+i*34
        if i==0 or i%2==1: rect(L,y,R-L,34,ink if i==0 else faded)
        color='#FFFFFF' if i==0 else ink
        text(L+12,y+22,label,11.7,'bold',color)
        if values:
            for x,val in zip(xs,values):
                text(x,y+22,val,12,'bold' if i!=1 else 'reg',color,'center')
        else:
            text((xs[0]+xs[-1])/2,y+22,'全量核验后显示',11.5,'reg',gray,'center')
    rect(L,698,R-L,.8,track)
    text(L,725,'每档准确率都按全部 30,000 张图片计算。预算决定其中有多少张使用适应后的预测。',10.9,'reg',gray,width=R-L)
    if d['detail']: text(L,758,d['detail'],11,'bold','#9F461B',width=R-L)
    rect(L,782,R-L,.9,track)
    footer = '每 50 张保存一次进度。重新打开文件可查看最新记录。'
    if d['final']: footer = '本次运行已结束，以上为最后保存的记录。'
    text(L,805,footer,10.8,'reg',gray)
    text(R,805,'ImageNet-R',10,'number',teal,'right')
    c.showPage()
    c.save()
    return buf.getvalue()

def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    folder = ROOT/'tmp'/'pdfs' if path==PDF else path.parent
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / (path.name+f'.{os.getpid()}.pending')
    try:
        tmp.write_bytes(data)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)

def publish(state):
    d = describe(state)
    for path, render in [(TEXT, text_version), (PDF, pdf_version)]:
        try:
            atomic(path, render(d))
        except PermissionError:
            # A Windows document viewer may have an open file lock.
            print('Waiting for access to', path, flush=True)

def read_state():
    return json.loads((OUT/'status.json').read_text(encoding='utf8'))

def follow():
    # Only needed for the already running supervisor that predates this format.
    import psutil
    owner = psutil.Process(read_state()['pid'])
    previous = None
    while True:
        try:
            state = read_state()
            if state['pid'] != owner.pid:
                return
            if state['phase'] not in FINAL and not owner.is_running():
                state.update(stage='任务中断',phase='error',detail='评测进程已退出。请核对运行日志。')
            if state != previous:
                publish(state)
                previous = state
            if state['phase'] in FINAL:
                return
        except Exception:
            traceback.print_exc()
            if not owner.is_running():
                return
        time.sleep(4)

if __name__=='__main__':
    if '--watch' in sys.argv:
        follow()
    else:
        publish(read_state())
