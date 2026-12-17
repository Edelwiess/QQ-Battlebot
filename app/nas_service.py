"""Long-running QQ gateway for one explicitly paired group."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import re
from pathlib import Path
import secrets
import signal
import threading
import time
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.request import Request,build_opener

from websocket import create_connection, WebSocketTimeoutException
from PIL import Image
from live_preview import FONT, commands, local_run, post_replies
from ocr_debug import Capture
from analysis_eta import Estimate
from probe import APP_ID, GATEWAY, NoRedirect, approved_media, current_text, image_links, post

SECRET_FILE=Path('/run/secrets/qq_app_secret')
GROUP_PATTERN=re.compile(r'[A-Za-z0-9_-]{1,128}')
stop=threading.Event()
WAITING_LIMIT=3
MAX_QUEUE_WAIT=210
NOTICE_LIMIT=12

class Token:
    def __init__(self,secret):
        self.secret=secret
        self.value=None
        self.exp=0
        self.lock=threading.Lock()
    def get(self):
        with self.lock:
            if time.monotonic()>=self.exp:
                result=post('/app/getAppAccessToken',{'appId':APP_ID,'clientSecret':self.secret})
                token=result.get('access_token')
                if not isinstance(token,str) or not token:
                    raise RuntimeError('QQ authentication rejected; verify AppSecret')
                try: ttl=int(result.get('expires_in',7200))
                except (TypeError,ValueError): ttl=7200
                self.value='QQBot '+token
                self.exp=time.monotonic()+max(1,ttl-90)
            return self.value

class Group:
    def __init__(self,path):
        self.path=path
        if path.is_file():
            self.value=path.read_text(encoding='ascii').strip()
            if not GROUP_PATTERN.fullmatch(self.value):raise ValueError('Invalid group binding')
        else:
            self.value=None
        self.code=None
        self.expires=0
        if not self.value:
            self.code=f'{secrets.randbelow(100_000_000):08d}'
            self.expires=time.monotonic()+600
            print(f'10 分钟内在你要绑定的 QQ 群 @勇猛之路战报，发：配对 {self.code}',flush=True)
    def pair(self,group,cmd):
        if (self.value or not self.code or time.monotonic()>self.expires
                or not secrets.compare_digest(cmd.encode(),f'配对 {self.code}'.encode())):
            return False
        if not GROUP_PATTERN.fullmatch(group):return False
        self.path.write_text(group,encoding='ascii')
        self.value=group
        self.code=None
        return True

def quoted_request(event,bound):
    if not bound or event.get('group_openid')!=bound:return None
    msg=event.get('id')
    if not isinstance(msg,str) or not msg or len(msg)>512:return None
    cfg=commands(current_text(event))
    if not cfg:return None
    source,urls=image_links(event)
    if source!='quoted' or len(urls)!=1:return None
    try:
        if not approved_media(urls[0]):return None
    except ValueError:
        return None
    return msg,urls[0],cfg

def analyze_event(auth,group,msg,url,cfg,capture=None,first_seq=1):
    replying=False
    try:
        with TemporaryDirectory(prefix='qq-') as td:
            root=Path(td)
            source=root/'source.img'
            cap=12*1024*1024
            with build_opener(NoRedirect()).open(Request(url),timeout=12) as resp:
                data=resp.read(cap+1)
            if len(data)>cap:raise ValueError('attachment too large')
            source.write_bytes(data)
            with Image.open(source) as im:
                if im.format not in ('JPEG','PNG','WEBP') or im.width*im.height>12_000_000:
                    raise ValueError('unsupported image')
                image_info=(im.format,im.width,im.height)
                im.verify()
            diagnostic={}
            error=None
            try: summary,files=local_run(source,root,*cfg,diagnostic=diagnostic)
            except (KeyError,ValueError) as exc:
                error=exc
                print('识别未完成：'+type(exc).__name__,flush=True)
                summary,files='没能完整识别。请引用一张完整的部队信息战报或卡组截图。',[]
            except Exception as exc:
                if capture is not None:
                    digest=capture.capture(data,image_info,diagnostic,error=exc)
                    if digest:print("OCR 调试图已保存："+digest,flush=True)
                raise
            if capture is not None:
                digest=capture.capture(data,image_info,diagnostic,error=error)
                if digest:print("OCR 调试图已保存："+digest,flush=True)
            replying=True
            count,errors=post_replies(post,auth,group,msg,summary,files,first_seq)
            print(f'QQ 已确认文字回复；图表 {count}/{len(files)} 张。',flush=True)
            if errors:print('媒体失败阶段：'+','.join(errors),flush=True)
            if diagnostic.get('issues'):
                print('识别待确认：'+'、'.join(diagnostic['issues']),flush=True)
            return bool(files) and count == len(files)
    except Exception as exc:
        print(f'单次分析未完成：{type(exc).__name__}',flush=True)
        if first_seq>1 and not replying:
            send_queue_note(auth,group,msg,'这张图片没能处理，请重新引用图片发「分析」。',first_seq)

def send_queue_note(auth,group,msg,content,seq=1):
    try:
        result=post('/v2/groups/'+group+'/messages',
                    dict(msg_type=0,content=content,msg_id=msg,msg_seq=seq),auth)
        if not result.get('id'):
            print('QQ 未确认队列提示。',flush=True)
    except Exception as exc:
        print('队列提示发送失败：'+type(exc).__name__,flush=True)

def notify_queue(token,group,msg,content):
    try:
        send_queue_note(token.get(),group,msg,content)
    except Exception as exc:
        print('队列提示鉴权失败：'+type(exc).__name__,flush=True)

def run_job(token,group,msg,url,cfg,capture,ack,queued_at,estimate=None):
    if ack is not None:
        # Order the receipt before the result, with a separate QQ message sequence.
        ack.result()
    try:
        auth=token.get()
    except Exception as exc:
        print('分析任务鉴权失败：'+type(exc).__name__,flush=True)
        return
    if ack is not None and time.monotonic()-queued_at>=MAX_QUEUE_WAIT:
        send_queue_note(auth,group,msg,'排队时间太长，来不及在 QQ 回复时限内出图，请重新发「分析」。',2)
        return
    started=time.monotonic()
    if analyze_event(auth,group,msg,url,cfg,capture,2 if ack is not None else 1) and estimate is not None:
        estimate.observe(time.monotonic()-started)

def submit_request(token,group,result,executor,notifier,state):
    # Admission runs only on the gateway thread. The one-worker executor is FIFO.
    msg,url,cfg=result
    jobs=state['jobs']
    for k in [k for k,v in jobs.items() if v.done()]:
        del jobs[k]
    seen=state['seen']
    if msg in seen or msg in jobs:return
    seen[msg]=None
    if len(seen)>512:del seen[next(iter(seen))]

    ahead=len(jobs)
    notices=state['notices']
    notices[:]=[v for v in notices if not v.done()]
    if ahead>=1+WAITING_LIMIT:
        # Limit overload replies too, so a burst cannot create an unbounded backlog.
        if len(notices)<NOTICE_LIMIT:
            notices.append(notifier.submit(notify_queue,token,group,msg,
                                          '分析队列已满，等出图后请重新发「分析」。'))
        else:
            print('队列已满，提示限流。',flush=True)
        return
    estimate=state.setdefault('estimate',Estimate())
    # One receipt only. All admitted jobs use 2 for the summary and 3–5
    # for media or its error note; sequence 1 belongs to the receipt.
    queued_at=time.monotonic()
    ack=notifier.submit(notify_queue,token,group,msg,estimate.message(ahead))
    jobs[msg]=executor.submit(run_job,token,group,msg,url,cfg,state.get('capture'),ack,queued_at,estimate)

def session(token,bound,executor,notifier,state):
    auth=token.get()
    with_socket=create_connection(GATEWAY,timeout=15)
    try:
        hello=json.loads(with_socket.recv())
        if hello.get('op')!=10:raise RuntimeError('unexpected gateway response')
        period=float(hello['d']['heartbeat_interval'])/1000
        if not 1<=period<=600:raise RuntimeError('invalid heartbeat interval')
        with_socket.send(json.dumps({'op':2,'d':{'token':auth,'intents':1<<25,'shard':[0,1]}}))
        with_socket.settimeout(1)
        seq=None; next_ping=time.monotonic()+period*.75; ready=False
        awaiting_ack=False; first=time.monotonic()
        while not stop.is_set():
            now=time.monotonic()
            if state.get('capture') is not None:
                state['capture'].periodic()
            if not ready and now>first+25:raise RuntimeError('gateway not ready')
            if now>=next_ping:
                if awaiting_ack:raise RuntimeError('heartbeat not acknowledged')
                with_socket.send(json.dumps({'op':1,'d':seq}))
                next_ping=now+period
                awaiting_ack=True
            try: raw=with_socket.recv()
            except WebSocketTimeoutException: continue
            if not raw:raise RuntimeError('gateway closed')
            event=json.loads(raw)
            if not isinstance(event,dict):continue
            if event.get('s') is not None:seq=event['s']
            op=event.get('op')
            if op in (7,9):raise RuntimeError('gateway reconnect requested')
            if op==11:awaiting_ack=False
            if op==1:
                with_socket.send(json.dumps({'op':1,'d':seq}))
            if op==0 and event.get('t')=='READY':
                ready=True
                state['ready_at']=time.monotonic()
                print('已连到 QQ。'+('仅处理已绑定 QQ 群。' if bound.value else '等待配对。'),flush=True)
                continue
            if not ready or op!=0 or event.get('t')!='GROUP_AT_MESSAGE_CREATE':continue
            d=event.get('d')
            if not isinstance(d,dict):continue
            group=d.get('group_openid')
            if not isinstance(group,str) or not GROUP_PATTERN.fullmatch(group):continue
            if not bound.value:
                if bound.pair(group,current_text(d)):
                    print('配对成功；现在可引用图片 @机器人发「分析」。',flush=True)
                continue
            result=quoted_request(d,bound.value)
            if not result:continue
            submit_request(token,group,result,executor,notifier,state)
    finally:with_socket.close()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    p.add_argument('--state',type=Path,default=Path('/state/group.txt'))
    args=p.parse_args()
    if args.check:
        from scan import art_bank
        from analyze import apk_data
        if not FONT:raise SystemExit('Missing CJK font')
        print('Local check: %d card templates, %d card records' % (len(art_bank()[1]),len(apk_data()['CardData'])))
        return
    for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,lambda *_:stop.set())
    secret_path=Path('/state/app_secret')
    warned=False
    while not stop.is_set():
        secret=os.environ.get('QQ_APP_SECRET','').strip()
        for path in (SECRET_FILE,secret_path):
            if path.is_file():
                try:
                    secret=path.read_text(encoding='utf-8-sig').strip()
                except OSError:
                    secret=''
                break
        if secret and secret!='123456' and len(secret)<=256:
            break
        if not warned:
            print('尚未配置 AppSecret：请在容器高级设置 → 环境变量，把 QQ_APP_SECRET 的 123456 替换为真实密钥。占位值不会发送给 QQ。',flush=True)
            warned=True
        stop.wait(3)
    if stop.is_set():return
    token=Token(secret);del secret
    bound=Group(args.state)
    state={'seen':{},'jobs':{},'notices':[],'ready_at':None,'capture':Capture(args.state.parent)}
    state['capture'].periodic()
    backoff=3
    with ThreadPoolExecutor(max_workers=2) as notifier, ThreadPoolExecutor(max_workers=1) as executor:
        while not stop.is_set():
            state['ready_at']=None
            try:session(token,bound,executor,notifier,state)
            except Exception as exc:
                if stop.is_set():break
                detail=f' HTTP {exc.code}' if isinstance(exc,HTTPError) else ''
                print(f'QQ 连接中断：{type(exc).__name__}{detail}；将自动重连。',flush=True)
                if state['ready_at'] and time.monotonic()-state['ready_at']>60:backoff=3
                stop.wait(backoff+secrets.randbelow(10)/10)
                backoff=min(backoff*2,90)
        executor.shutdown(cancel_futures=True)
        notifier.shutdown(cancel_futures=True)

if __name__=='__main__':main()
