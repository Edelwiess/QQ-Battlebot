"""One-shot QQ test: run the existing game analyzer on an explicitly quoted image."""
import argparse
import base64
import json
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import sys
from urllib.error import HTTPError

os.environ.setdefault('LPI_SKILL_DIR',str(Path.home()/'.codex'/'skills'/'road-to-valor-lpi')
                      if os.name=='nt' else str(Path(__file__).resolve().parents[1]/'road-to-valor-lpi'))
for _k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[_k]="2"
from analyze import analyze
from scan import report,POS
from auto_layout import auto_report

FONT=next((f for f in ('C:/Windows/Fonts/msyh.ttc','/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc') if Path(f).is_file()),None)

def local_run(source,out,rows=0,hq=None,diagnostic=None):
    if rows:
        data,issues,_=report(source,rows)
        kind="1v1" if rows==1 else "2v2"
    else:
        kind,data,issues=auto_report(source,hq)
    label={"deck":"卡组","1v1":"1v1 战报","2v2":"2v2 战报"}[kind]
    if diagnostic is not None:
        diagnostic.update(layout=kind)
        if data.get('level_audit'):diagnostic['level_audit']=data['level_audit']
        if data.get("image_rotation"):diagnostic.update(image_rotation=data["image_rotation"])
    if hq:
        if len(hq)!=len(data["players"]):
            return f"识别为{label}，请输入 {len(data['players'])} 个大本等级，或直接发「分析」。",[]
        for player,lv in zip(data['players'],hq):player['hq']=lv
        issues=[i for i in issues if not i.endswith('大本')]
    crown_estimate=[i for i in issues if i.endswith("王牌")]
    hq_slots=[i for i in issues if i.endswith("大本")]
    issues=[i for i in issues if not i.endswith(("王牌","大本"))]
    positions={"deck":["卡组"],"1v1":["左方","右方"],"2v2":POS}[kind]
    partial=[]
    handled=set()
    for idx,player in enumerate(data["players"]):
        scan_pos="" if kind=="deck" else POS[idx]
        display=positions[idx]
        if scan_pos+"大本" in hq_slots:player["hq"]=None
        for k,row in enumerate(player["cards"]):
            slot=('上' if k<4 else '下')+str(k%4+1)
            bad_art=scan_pos+slot+"卡面"
            bad_level=scan_pos+slot+"等级"
            if bad_art in issues or bad_level in issues or row["level"] is None:
                row["unread"]=True
                row["fee_unknown"]=bad_art in issues
                handled.update((bad_art,bad_level))
                partial.append(display+slot+("卡面" if row["fee_unknown"] else "等级"))
    if issues or partial:
        if diagnostic is not None:
            diagnostic.update(stage='recognition_incomplete', issues=(partial or issues)[:7],issue_count=len(partial or issues))
        if set(issues)-handled or any(sum(not r.get("unread",False) for r in q["cards"])<4 for q in data["players"]):
            what=f'识别为{label}，待确认：'+'、'.join((partial or issues)[:7])+(' 等' if len(partial or issues)>7 else '')+'。'
            return what,[]
    lines=analyze(data,out,FONT,crown_estimate=bool(crown_estimate))
    if partial:
        where="、".join(partial[:7])+(" 等" if len(partial)>7 else "")
        lines.insert(0,"缺卡初算：未读到 "+where+"，先按已识别卡出图，不判全队领先。")
    if crown_estimate:
        if diagnostic is not None:
            diagnostic.update(stage="crown_estimate",crown_slots=crown_estimate)
        lines.insert(0,"初算："+ "、".join(crown_estimate[:7])+
                     (" 等" if len(crown_estimate)>7 else "")+"金冠不清，暂按普通卡；已确认的王牌照常计入。")
    pos={"deck":["卡组"],"1v1":["左方","右方"],"2v2":POS}[kind]
    missing=[name for name,player in zip(pos,data["players"]) if player["hq"] is None]
    if missing:
        if diagnostic is not None:diagnostic.update(hq_unread=missing)
        lines.append("、".join(missing)+"的大本未读到，略去其自身等压；不影响统一基准和火力对比。")
    return f'{label}｜统一 15 级基准\n'+'\n'.join(lines),[out/'lpi.png',out/'firepower.png']

def post_replies(post,auth,group,msg,summary,images,first_seq=1):
    prefix='/v2/groups/'+group
    def send(payload,seq):
        r=post(prefix+'/messages',dict(payload,msg_id=msg,msg_seq=seq),auth)
        if not r.get('id'):
            raise RuntimeError(f'QQ 未确认发送第 {seq} 条回复')
    send({'msg_type':0,'content':summary},first_seq)
    sent=0; errors=[]
    for seq,im in enumerate(images,first_seq+1):
        stage='read'
        try:
            data=im.read_bytes()
            if len(data)>4_000_000:raise RuntimeError('chart exceeds upload limit')
            stage='upload'
            media=post(prefix+'/files',{'file_type':1,'file_data':base64.b64encode(data).decode('ascii'),'srv_send_msg':False},auth)
            info=media.get('file_info')
            if not info:
                code=media.get('code')
                errors.append('upload:QQ:'+str(code) if type(code) is int else 'upload:missing_file_info')
                continue
            stage='send'
            send({'msg_type':7,'media':{'file_info':info}},seq)
            sent+=1
        except Exception as e:
            code=getattr(e,'code',None)
            errors.append(stage+(':'+str(code) if type(code) is int else ':'+type(e).__name__))
    if errors:
        try:send({'msg_type':0,'content':'文字结果已发；图表上传未全部成功。'},first_seq+3)
        except Exception:pass
    return sent,errors

def commands(text):
    parts=text.strip().split()
    if not parts or parts[0] not in ('分析','战报分析'):return None
    if len(parts)==1:return (0,None)
    if len(parts)-1 not in (1,2,4) or any(not re.fullmatch(r'(?:[1-9]|1[0-5])',x) for x in parts[1:]):
        return None
    return 0,[int(x) for x in parts[1:]]

def run_live():
    from getpass import getpass,GetPassWarning
    import warnings
    from urllib.request import Request,build_opener
    from websocket import create_connection,WebSocketTimeoutException
    from probe import APP_ID,GATEWAY,NoRedirect,post,current_text,image_links,approved_media
    from PIL import Image
    state=Path(__file__).resolve().with_name('analysis-status.json')
    def save(value,**more):
        state.write_text(json.dumps(dict(status=value,**more),ensure_ascii=False),encoding='utf-8')
    if not sys.stdin.isatty():raise RuntimeError('请在本地窗口输入 AppSecret')
    with warnings.catch_warnings():
        warnings.simplefilter('error',GetPassWarning)
        secret=getpass('QQ 开放平台 AppSecret（不显示、不保存）：').strip()
    token=post('/app/getAppAccessToken',{'appId':APP_ID,'clientSecret':secret}).get('access_token')
    del secret
    if not token:raise RuntimeError('QQ 拒绝接入凭证')
    auth='QQBot '+token
    ws=create_connection(GATEWAY,timeout=15)
    try:
        hello=json.loads(ws.recv())
        if hello.get('op')!=10:raise RuntimeError('QQ 网关未确认')
        interval=max(1,hello['d']['heartbeat_interval']/1000)
        ws.send(json.dumps({'op':2,'d':{'token':auth,'intents':1<<25,'shard':[0,1]}}))
        ws.settimeout(1); end=time.monotonic()+600; hb=time.monotonic()+interval*.75
        seq=None;ready=False;handled=set();test_group=None;attempts=0
        while time.monotonic()<end:
            if time.monotonic()>=hb:
                ws.send(json.dumps({'op':1,'d':seq}));hb=time.monotonic()+interval
            try:raw=ws.recv()
            except WebSocketTimeoutException:continue
            if not raw:raise RuntimeError('QQ 已断开连接')
            p=json.loads(raw);seq=p.get('s',seq)
            if p.get('op') in (7,9):raise RuntimeError('QQ 网关要求重新连接')
            if p.get('op')==0 and p.get('t')=='READY' and not ready:
                ready=True;save('ready')
                print('已连到 QQ。请在测试群回复一张图片，@勇猛之路战报 并发送：分析',flush=True)
            if not ready or p.get('op')!=0 or p.get('t')!='GROUP_AT_MESSAGE_CREATE':continue
            d=p.get('d') or {}; cfg=commands(current_text(d))
            if not cfg:continue
            group=d.get('group_openid','');msg=d.get('id')
            if not isinstance(group,str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,128}',group) or not isinstance(msg,str) or not msg:continue
            if (test_group is not None and group!=test_group) or msg in handled:continue
            handled.add(msg)
            source,urls=image_links(d)
            if source!='quoted' or len(urls)!=1 or not approved_media(urls[0]):
                print('没有收到一张可读取的引用图，请重新引用截图。',flush=True)
                save('no_usable_quote');continue
            test_group=group; attempts+=1
            with TemporaryDirectory(prefix='qq-lpi-') as td:
                out=Path(td); im=out/'screenshot.img'; diagnostic={}
                try:
                    with build_opener(NoRedirect()).open(Request(urls[0]),timeout=12) as f:
                        body=f.read(12*1024*1024+1)
                    if len(body)>12*1024*1024:raise ValueError('large')
                    im.write_bytes(body)
                    with Image.open(im) as a:
                        if a.format not in ('JPEG','PNG','WEBP') or a.width*a.height>25_000_000:raise ValueError('format')
                        a.verify()
                    try:
                        summary,files=local_run(im,out,*cfg,diagnostic=diagnostic)
                    except (KeyError,ValueError) as e:
                        diagnostic.update(stage='analysis_incomplete', error_type=type(e).__name__)
                        summary,files='没能完整识别。请发保留八张卡和平均费用的卡组图，或完整的「部队信息」战报图。',[]
                except Exception as e:
                    save('download_failed',reason=type(e).__name__)
                    print('未能读取引用图片。',flush=True);continue
                delivered,errors=post_replies(post,auth,group,msg,summary,files)
            save('reply_confirmed',charts_sent=delivered,charts_attempted=len(files),chart_errors=errors,**diagnostic)
            print(f'QQ 已确认文字回复；已确认图表 {delivered}/{len(files)} 张。',flush=True)
            if attempts>=6:return
            print(summary,flush=True)
            print('\u5982\u679c\u8981\u91cd\u8bd5\uff0c\u8bf7\u5728\u6d4b\u8bd5\u7a97\u53e3\u5173\u95ed\u524d\u7528\u540c\u4e00\u53e3\u4ee4\u56de\u590d\u56fe\u7247\u3002',flush=True)
        if not handled:save('timed_out',connected=ready)
        print('测试超时。',flush=True)
    finally:ws.close()

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dry-run',type=Path)
    ap.add_argument('--out',type=Path,default=Path('.'))
    ap.add_argument('--1v1',dest='solo',action='store_true')
    ap.add_argument('--hq',nargs='+',type=int)
    a=ap.parse_args()
    try:
        if a.dry_run:
            print(local_run(a.dry_run,a.out,1 if a.solo else 0,a.hq)[0])
        else:run_live()
    except HTTPError as e:
        print(f'QQ 请求未成功，HTTP {e.code}（未记录密钥或消息内容）。')
        sys.exit(1)
    except Exception as e:
        print(f'试算停止：{type(e).__name__}（未记录密钥或消息内容）。')
        sys.exit(1)
