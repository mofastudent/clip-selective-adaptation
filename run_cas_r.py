"""Run and monitor only ImageNet-R. The child processes have separate inference and metrics environments."""
import argparse
import csv
import ctypes
from datetime import datetime
from html import escape
import json
from pathlib import Path
import os
import subprocess
import sys
import time
import traceback

from get_imagenet_r import ROOT,TAR,SIZE,TMP
RUN=ROOT/'results'/'cas_imagenet_r'
OUT=ROOT/'output'/'cas_imagenet_r'
LOG=ROOT/'logs'
METRIC=ROOT/'.cas-metrics'/'Scripts'/'python.exe'
PY=ROOT/'.venv'/'Scripts'/'python.exe'
MODELS={'ViT-B-16':'ViT-B/16','RN50':'RN50'}
COUNT=30000
env=os.environ.copy()
env.update(PYTHONIOENCODING='utf-8',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
def now(): return datetime.now().astimezone().isoformat(timespec='seconds')
def read(path):
    if not path.exists(): return {}
    return json.loads(path.read_text(encoding='utf8'))

def write(path,value):
    tmp=path.with_suffix(path.suffix+'.pending')
    tmp.write_text(value,encoding='utf8')
    for attempt in range(6):
        try:
            tmp.replace(path)
            return
        except PermissionError: time.sleep(.1*(attempt+1))

def downloaded():
    if TAR.exists(): return TAR.stat().st_size
    return sum(p.stat().st_size for p in TMP.glob('*.chunk') if p.exists())

def update(stage,phase,active='',pid=0,detail=''):
    try:
        amount=downloaded()
        models={arch:read(RUN/arch/'progress.json') for arch in MODELS}
        state=dict(dataset='ImageNet-R',stage=stage,phase=phase,active=active,pid=os.getpid(),child=pid,
                   updated=now(),downloaded=amount,total_bytes=SIZE,models=models,detail=detail)
        write(OUT/'status.json',json.dumps(state,ensure_ascii=False,indent=2))
        try:
            from cas_r_progress import publish
            publish(state)
        except Exception:
            traceback.print_exc()
        page(state)
    except (OSError,ValueError) as err:
        print(now(),'monitor refresh:',err,flush=True)

def page(st):
    parts=[]
    for arch,label in MODELS.items():
        p=st['models'][arch]
        done=p.get('done',0)
        checked=(RUN/arch/'top1.csv').exists()
        status='已核验' if checked else '已完成推理' if p.get('complete') else '进行中' if st['active']==arch else '待续跑' if done else '已排队'
        if st['phase']=='error' and not p.get('complete') and st['active']==arch: status='中断'
        elapsed=p.get('elapsed_seconds',0)
        timing='准备中' if st['active']==arch else '—'
        if done>0:
            timing=f"已用 {elapsed/3600:.2f} 小时"
            if done>=50 and done<COUNT and arch==st['active']:
                timing+=f" · 本模型估计还需 {(COUNT-done)*elapsed/done/3600:.1f} 小时"
        chunk=f"<section><div class='head'><h2>{label}</h2><strong>{status}</strong></div><progress value='{done}' max='{COUNT}'></progress><div class='head'><b>{done:,} / 30,000 张 &nbsp; {done/COUNT:.2%}</b><small>{timing}</small></div>"
        if checked:
            with (RUN/arch/'top1.csv').open('r',encoding='utf-8-sig',newline='') as f:
                chosen=[r for r in csv.DictReader(f) if r['strategy']=='CAS']
            chunk+="<table><tr><th>适应预算</th>"+''.join(f"<th>{r['budget_pct']}%</th>" for r in chosen)+"</tr><tr><th>CAS + TPT</th>"+''.join(f"<td>{float(r['top1_pct']):.2f}%</td>" for r in chosen)+"</tr></table>"
        parts.append(chunk+'</section>')
    msg=escape(st['stage'])
    if st['phase']=='download':
        msg+=f" · {st['downloaded']/SIZE:.1%}"
    links=[]
    if (OUT/'ImageNet-R_CAS_Top1.csv').exists(): links.append("<a href='ImageNet-R_CAS_Top1.csv'>下载准确率 CSV</a>")
    if (ROOT/'output'/'pdf'/'ImageNet-R_CAS_TPT_实验结果.pdf').exists(): links.append("<a href='../pdf/ImageNet-R_CAS_TPT_实验结果.pdf'>打开 PDF 报告</a>")
    final=st['phase'] in ('complete','error','warning')
    refresh='' if final else '<meta http-equiv="refresh" content="30">'
    body=f"""<!doctype html><html lang="zh-CN"><head><meta charset="UTF-8">{refresh}<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ImageNet-R 实验进度</title><style>
*{{box-sizing:border-box}}body{{background:#f4f7f9;color:#132f45;margin:0;font:16px/1.6 "Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}}main{{max-width:830px;background:white;margin:4vh auto;padding:clamp(18px,5vw,52px);border-top:5px solid #09756b}}
header{{border-bottom:1px solid #bdd0d8;padding-bottom:22px}}section{{padding:26px 0;border-bottom:1px solid #d2dfe5}}
h1,h2,p{{margin:0 0 6px}}h1{{font-size:32px}}h2{{font-size:21px}}small,footer,p{{font-size:14px;color:#496477}}strong,a{{color:#006e64}}.head{{display:flex;gap:8px;justify-content:space-between;align-items:baseline;flex-wrap:wrap}}progress{{width:100%;height:14px;margin:10px 0 15px;accent-color:#007569}}a{{margin-right:20px}}table{{width:100%;margin-top:18px;text-align:center;font-size:14px;border-collapse:collapse}}th,td{{padding:6px}}tr:last-child{{background:#e1f4ee}}footer{{padding-top:23px}}.note{{color:#a34118}}.k{{font-size:12px;letter-spacing:.15em;font-weight:bold;color:#006e64}}
</style></head><body><main><header><div class="k">OPENAI CLIP &nbsp; / &nbsp; CAS + TPT</div><h1>ImageNet-R 实验进度</h1>
<p>30,000 张图片 · 200 类 · 适应预算 10%、30%、50%、70%</p><div class="head"><strong>{msg}</strong><small>更新于 {st['updated'][:19].replace('T',' ')}（本机时间）</small></div></header>
{''.join(parts)}<footer><p class="note">{escape(st['detail'])}</p>
<p>每 50 张保存一次进度。每个模型完成全量核验后显示 Top-1 准确率，避免按类别顺序读取造成偏差。</p>
<p>{'本次任务已结束。' if final else '本地页面每 30 秒刷新一次。'} <a href="../../logs/cas_r.out.log">查看日志</a>{''.join(links)}</p></footer></main></body></html>"""
    write(OUT/'progress.html',body)

def execute(exe,script,args,phase,label,active='',attempts=1):
    for trial in range(attempts):
        print(now(),label,script,*args,flush=True)
        child=subprocess.Popen([str(exe),'-u','-B',script,*args],cwd=ROOT,env=env,creationflags=subprocess.CREATE_NO_WINDOW)
        while True:
            update(label,phase,active,child.pid)
            try:
                rc=child.wait(timeout=20)
                break
            except subprocess.TimeoutExpired: pass
        if rc==0: return
        print(now(),script,'exited',rc,flush=True)
        if trial+1<attempts:
            update(label,phase,active,detail='上次进程中断，正在从已保存的位置重试。')
            time.sleep(20)
    raise RuntimeError(f'{script} exit {rc}')

def wait_previous_download():
    pid_file=LOG/'cas_r_data.pid'
    if not TAR.exists() and pid_file.exists():
        api=ctypes.WinDLL('kernel32',use_last_error=True)
        api.OpenProcess.restype=ctypes.c_void_p
        api.WaitForSingleObject.argtypes=[ctypes.c_void_p,ctypes.c_ulong]
        api.CloseHandle.argtypes=[ctypes.c_void_p]
        pid=int(pid_file.read_text().strip())
        handle=api.OpenProcess(0x100000,False,pid)
        if handle:
            try:
                while not TAR.exists():
                    update('正在下载 ImageNet-R','download',pid=pid)
                    if api.WaitForSingleObject(handle,12000)!=258: break
            finally:
                api.CloseHandle(handle)
    if not TAR.exists():
        execute(PY,'get_imagenet_r.py',[],'download','正在续传 ImageNet-R',attempts=3)

def pipeline(resume_published=False):
    wait_previous_download()
    execute(PY,'prepare_cas_r.py',[],'prepare','正在核对原始归档、图片与类别')
    for arch,label in MODELS.items():
        p=read(RUN/arch/'progress.json')
        if not (p.get('complete') and p.get('done')==COUNT and (RUN/arch/'predictions.csv').is_file()):
            args=['--models',arch]
            if resume_published and arch=='ViT-B-16':
                args.append('--resume-published')
            execute(PY,'cas_imagenet_r.py',args,'inference',f'{label} 正在评测',arch,3)
        if arch=='ViT-B-16':
            execute(METRIC,'report_cas_r.py',['--one',arch],'validate','核验 ViT-B/16 的 16 个预算结果',arch,2)
    execute(METRIC,'report_cas_r.py',[],'validate','核验两种架构的全部结果',attempts=2)
    notices=[]
    try:
        execute(PY,'replay_cas_r.py',[],'replay','原始结果已核验，正在检查混合精度更新',attempts=2)
    except Exception:
        traceback.print_exc()
        notices.append('补充数值复核未完成，原始结果已保存。')
    try:
        execute(PY,'render_cas_r.py',[],'report','正在生成报告',attempts=2)
    except Exception:
        traceback.print_exc()
        notices.append('PDF 未生成，已核验的 CSV 可以直接查看。')
    update('评测完成','warning' if notices else 'complete',detail=''.join(notices))
    print(now(),'ImageNet-R finished.',notices,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume-published',action='store_true',
                        help='Resume ViT-B-16 at image 11,251 if no local checkpoint exists.')
    opts=parser.parse_args()
    import msvcrt
    LOG.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/'run.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        try:
            print(now(),'ImageNet-R started',os.getpid(),flush=True)
            pipeline(opts.resume_published)
        except Exception as error:
            print(now(),'Pipeline failed',repr(error),flush=True)
            update('任务中断','error',detail='请查看 logs/cas_r.err.log。已完成的检查点保留在本地。')
            raise
        finally:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)
