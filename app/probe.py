"""One-shot QQ group attachment test. No secret, URL, or chat content in logs."""
import argparse
from getpass import GetPassWarning,getpass
import json
from pathlib import Path
import re
import secrets
import time
from urllib.error import HTTPError
from urllib.request import Request,HTTPRedirectHandler,build_opener
import sys
import warnings

API='https://api.bot.qq.com'
GATEWAY='wss://api.bot.qq.com/websocket/'
import os
APP_ID=os.environ.get('QQ_APP_ID','').strip()
STATE=Path(__file__).resolve().with_name('probe-status.json')

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        return None

def post(path, payload, auth=None):
    headers={'Content-Type':'application/json','Accept':'application/json'}
    if auth:
        headers['Authorization']=auth
    req=Request(API+path,data=json.dumps(payload,ensure_ascii=False).encode(),headers=headers,method='POST')
    with build_opener(NoRedirect()).open(req,timeout=20) as f:
        return json.loads(f.read(256*1024))

def current_text(d):
    import unicodedata
    def clean(value):
        if not isinstance(value,str):
            return ""
        value=unicodedata.normalize("NFKC",value)
        value=re.sub(r"<@!?[\w-]+>","",value.replace("\u200b",""))
        return " ".join(value.split())
    text=clean(d.get("content"))
    elements=d.get("msg_elements")
    if is_quote(d) and isinstance(elements,list) and len(elements)>1 and isinstance(elements[1],dict):
        return clean(elements[1].get("content")) or text
    return text

def is_quote(d):
    return str(d.get("message_type"))=="103"

def image_links(d):
    def collect(rows):
        if not isinstance(rows,list):
            return []
        out=[]
        for item in rows[:16]:
            if not isinstance(item,dict):
                continue
            mime=item.get("content_type") or ""
            url=item.get("url")
            if isinstance(mime,str) and mime.lower().split(";",1)[0].startswith("image/") and isinstance(url,str) and url.strip():
                url=url.strip()
                if url.startswith("//"):
                    url="https:"+url
                elif "://" not in url:
                    url="https://"+url
                out.append(url)
        return out
    quoted=[]
    ref=d.get("message_reference")
    if isinstance(ref,dict):
        for k in ("message","referenced_message","source_message"):
            original=ref.get(k)
            if isinstance(original,dict):
                quoted.extend(collect(original.get("attachments")))
    elements=d.get("msg_elements")
    if is_quote(d) and isinstance(elements,list) and elements and isinstance(elements[0],dict):
        quoted.extend(collect(elements[0].get("attachments")))
    if quoted or is_quote(d) or (isinstance(ref,dict) and ref.get("message_id")):
        return "quoted",list(dict.fromkeys(quoted))
    return "direct",list(dict.fromkeys(collect(d.get("attachments"))))

def approved_media(url):
    from urllib.parse import urlsplit
    x=urlsplit(url)
    host=x.hostname or ""
    domains=("nt.qq.com.cn","nt.qq.com","qpic.cn","grouppro.grouppro.qq.com")
    return (x.scheme=="https" and not x.username and not x.password and x.port in (None,443)
        and any(host==d or host.endswith("."+d) for d in domains))

def verify_image(url):
    from io import BytesIO
    from PIL import Image
    if not approved_media(url):
        raise ValueError("unapproved image host")
    cap=12*1024*1024
    with build_opener(NoRedirect()).open(Request(url),timeout=12) as f:
        data=f.read(cap+1)
    if len(data)>cap:
        raise ValueError("image too large")
    with Image.open(BytesIO(data)) as im:
        if im.format not in ("JPEG","PNG","WEBP") or im.width*im.height>25_000_000:
            raise ValueError("unsupported image")
        im.verify()

def matching(payload, key):
    if payload.get('op')!=0 or payload.get('t')!='GROUP_AT_MESSAGE_CREATE':
        return None
    d=payload.get('d') or {}
    group=d.get('group_openid')
    msg=d.get('id')
    if not isinstance(group,str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,128}',group) or not isinstance(msg,str) or not msg:
        return None
    if current_text(d)!='战报测试 '+key:
        return None
    return group,msg,len(image_links(d)[1])


def write_status(status, **details):
    STATE.write_text(json.dumps(dict(status=status,**details),ensure_ascii=False),encoding='utf-8')

def run():
    from websocket import create_connection,WebSocketTimeoutException
    if not sys.stdin.isatty():
        raise RuntimeError('请在你自己的 PowerShell 窗口运行，不能在聊天或代理终端输入密钥')
    with warnings.catch_warnings():
        warnings.simplefilter('error',GetPassWarning)
        secret=getpass('QQ 开放平台 AppSecret（不显示、不保存）：').strip()
    if not secret:raise RuntimeError('未输入 AppSecret')
    rsp=post('/app/getAppAccessToken',{'appId':APP_ID,'clientSecret':secret})
    del secret
    token=rsp.get('access_token')
    if not token:
        write_status('token_rejected',code=rsp.get('code'))
        raise RuntimeError('QQ 拒绝接入凭证，请在后台核对当前机器人 AppSecret')
    auth='QQBot '+token
    with_socket=create_connection(GATEWAY,timeout=15)
    try:
        hello=json.loads(with_socket.recv())
        if hello.get('op')!=10:raise RuntimeError('未收到 QQ 网关问候')
        interval=max(1,hello['d']['heartbeat_interval']/1000)
        with_socket.send(json.dumps({'op':2,'d':{'token':auth,'intents':1<<25,'shard':[0,1]}}))
        with_socket.settimeout(1)
        stop=time.monotonic()+300
        hb=time.monotonic()+interval*.75
        seq=None
        key=secrets.token_hex(4)
        ready=False
        while time.monotonic()<stop:
            now=time.monotonic()
            if now>=hb:
                with_socket.send(json.dumps({'op':1,'d':seq}))
                hb=now+interval
            try:
                raw=with_socket.recv()
            except WebSocketTimeoutException:
                continue
            if not raw:raise RuntimeError('QQ 网关关闭了连接')
            payload=json.loads(raw)
            if payload.get('s') is not None:seq=payload['s']
            if payload.get('op') in (7,9):raise RuntimeError('QQ 网关要求重新连接或没有接受当前会话')
            if payload.get('op')==0 and payload.get('t')=='READY' and not ready:
                ready=True
                write_status('ready')
                print(f'已连到 QQ。先在测试群发一张截图，再长按截图点回复，@勇猛之路战报 并发：战报测试 {key}',flush=True)
            match=matching(payload,key) if ready else None
            if match:
                group,msg,n=match
                source, urls=image_links(payload["d"])
                if n!=1:
                    print('QQ 没有提供恰好一张原图附件。请引用一张截图，不要引用多张。',flush=True)
                    write_status('message_only',image_count=n,source=source)
                    continue
                try:
                    verify_image(urls[0])
                except Exception as e:
                    write_status('image_link_unusable',source=source,error_type=type(e).__name__)
                    print('收到图片引用，但未能读取图片；未运行分析。',flush=True)
                    continue
                label='引用的图片' if source=='quoted' else '随消息附带的图片'
                r=post('/v2/groups/'+group+'/messages',{'msg_type':0,'content':f'战报测试通过：已读取 1 张{label}。本条只验证接入，未运行等压分析。','msg_id':msg,'msg_seq':1},auth)
                if not r.get('id'):
                    write_status('image_received_reply_unconfirmed',code=r.get('code'))
                    raise RuntimeError('收到图片附件，但 QQ 未确认回复')
                write_status('image_received_and_reply_confirmed',image_count=n,source=source)
                print('完成：收到一张图片附件，QQ 已确认回复。',flush=True)
                return 0
        write_status('timed_out',connected=ready)
        print('测试超时；未确认群里图片及回复。',flush=True)
        return 1
    finally:
        with_socket.close()

if __name__=='__main__':
    try:
        sys.exit(run())
    except HTTPError as exc:
        print(f'QQ 接入失败，HTTP {exc.code}。未记录请求内容。')
        sys.exit(1)
    except (ImportError, RuntimeError) as exc:
        print(str(exc))
        sys.exit(1)
    except (Exception, KeyboardInterrupt) as exc:
        print(f'测试停止：{type(exc).__name__}。未记录会话或凭证。')
        sys.exit(1)
