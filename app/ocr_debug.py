"""Opt-in local retention of ORIGINAL quoted attachments when recognition is incomplete or flagged for review."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
from functools import lru_cache
from datetime import datetime, timezone
from tempfile import NamedTemporaryFile
from threading import RLock
import time

FORMATS={"JPEG":".jpg","PNG":".png","WEBP":".webp"}
AGE=7*24*3600
MAX_FILES=20
MAX_BYTES=80*1024*1024
FILE=re.compile(r'([0-9a-f]{64})\.(jpg|png|webp|json)')
SLOT=re.compile(r'(?:(?:左上|右上|左下|右下|左方|右方|卡组)?(?:[上下][1-4])?(?:等级|卡面|王牌|大本)|王牌标记|左上|右上|左下|右下|左方|右方|卡组)')
BUILD="Qu605-OCR-Level135Max"

@lru_cache(maxsize=1)
def build_info():
    import scan,auto_layout,read_image
    return {"build":BUILD, **{name:hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest()
            for name,mod in (("scan",scan),("auto_layout",auto_layout),("read_image",read_image))}}

def sanitize_audit(items):
    if not isinstance(items, dict):return {}
    result={}
    for slot, item in list(items.items())[:32]:
        if not (isinstance(slot,str) and SLOT.fullmatch(slot) and isinstance(item,dict)):continue
        if item.get("ruling") not in ("corrected","review","unresolved"):continue
        fields={}
        for k in ("previous","label","digit"):
            v=item.get(k)
            if v is None or type(v) is int and 1<=v<=15:fields[k]=v
        if type(item.get("votes")) is int and 0<=item["votes"]<=5:fields["votes"]=item["votes"]
        if type(item.get("score")) in (int,float) and 0<=item["score"]<=1:fields["score"]=round(item["score"],3)
        result[slot]=dict(fields,ruling=item["ruling"])
    return result


def _write(dest,payload):
    tmp=None
    try:
        with NamedTemporaryFile(dir=dest.parent,prefix=".new-",delete=False) as f:
            tmp=Path(f.name)
            f.write(payload)
        os.replace(tmp,dest)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)

class Capture:
    def __init__(self,state):
        self.root=Path(state)
        self.directory=self.root/"ocr-debug"
        self.marker=self.root/"ocr-debug.enabled"
        self.lock=RLock()
        self.last_sweep=0.

    def enabled(self):
        return not self.marker.is_symlink() and self.marker.is_file()

    def prepare(self):
        self.directory.mkdir(mode=0o700,exist_ok=True)
        if self.directory.is_symlink() or not self.directory.is_dir():
            raise OSError("invalid local debug directory")
        self.directory.chmod(0o700)
        # Verify the actual container account can write, not just inspect a mode bit.
        with NamedTemporaryFile(dir=self.directory,prefix=".check-"):
            pass

    def enable(self):
        self.prepare()
        _write(self.marker,b"enabled\n")

    def disable(self):
        self.marker.unlink(missing_ok=True)

    def _prune(self,now):
        if self.directory.is_symlink() or not self.directory.is_dir():
            return
        groups={}
        for path in self.directory.iterdir():
            m=FILE.fullmatch(path.name)
            if m and not path.is_symlink() and path.is_file():
                groups.setdefault(m[1],[]).append((path,path.stat()))
            elif path.name.startswith(".new-") and not path.is_symlink() and path.is_file() and now-path.stat().st_mtime>3600:
                path.unlink(missing_ok=True)
        size=kept=0
        for group in sorted(groups.values(),key=lambda g:max(s.st_mtime for _,s in g),reverse=True):
            n=sum(s.st_size for _,s in group)
            if now-max(s.st_mtime for _,s in group)>AGE or kept>=MAX_FILES or size+n>MAX_BYTES:
                for path,_ in group:path.unlink(missing_ok=True)
            else:
                kept+=1
                size+=n

    def periodic(self):
        with self.lock:
            now=time.monotonic()
            if now<self.last_sweep:return
            self.last_sweep=now+3600
            try:self._prune(time.time())
            except OSError:print("OCR 调试目录清理失败。",flush=True)

    def capture(self,data,image,diagnostic,error=None):
        if not self.enabled():
            return None
        audit=sanitize_audit(diagnostic.get("level_audit"))
        if not (error or audit or any(diagnostic.get(k) for k in ("issues","hq_unread","crown_slots"))):
            return None
        fmt,w,h=image
        if fmt not in FORMATS:return None
        brief={k:[x for x in diagnostic.get(k,[])[:32] if isinstance(x,str) and SLOT.fullmatch(x)]
               for k in ("issues","hq_unread","crown_slots")}
        with self.lock:
            if not self.enabled():return None
            try:
                self.prepare()
                digest=hashlib.sha256(data).hexdigest()
                path=self.directory/(digest+FORMATS[fmt])
                _write(path,data)
                info={"sha256":digest,"bytes":len(data),"format":fmt,"width":w,"height":h,
                      "captured_at":datetime.now(timezone.utc).isoformat(timespec="seconds"),
                      "layout":diagnostic.get("layout") if diagnostic.get("layout") in ("1v1","2v2","deck") else None,
                      "rotation":180 if diagnostic.get("image_rotation")==180 else 0,
                      **brief,**build_info()}
                if audit:info["level_audit"]=audit
                if error:info["error_type"]=type(error).__name__
                _write(self.directory/(digest+".json"),json.dumps(info,ensure_ascii=False,indent=2).encode("utf-8"))
                self._prune(time.time())
                return digest[:12]
            except Exception as exc:
                # A full/unwritable debug directory must not break the bot reply.
                print("OCR 调试图未保存："+type(exc).__name__,flush=True)
                return None

def saved_images(capture):
    if capture.directory.is_symlink() or not capture.directory.is_dir():
        return []
    return sorted((p for p in capture.directory.iterdir()
                   if FILE.fullmatch(p.name) and p.suffix in FORMATS.values()
                   and not p.is_symlink() and p.is_file()),
                  key=lambda p:p.stat().st_mtime,reverse=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("prepare","enable","disable","status","list","pick"))
    parser.add_argument("id",nargs="?")
    parser.add_argument("--state-dir",default="/state")
    args=parser.parse_args()
    capture=Capture(args.state_dir)
    if args.action=="status":
        print("OCR 调试："+("开启" if capture.enabled() else "关闭"))
        print("版本："+BUILD)
    elif args.action=="list":
        print("OCR 调试："+("开启" if capture.enabled() else "关闭"))
        files=saved_images(capture)
        for p in files:
            date=datetime.fromtimestamp(p.stat().st_mtime,timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
            print(p.stem[:12],date,p.stat().st_size,"bytes")
        if not files:print("没有保存的图片。")
    elif args.action=="pick":
        files=saved_images(capture)
        if args.id:
            if not re.fullmatch(r"[0-9a-f]{8,64}",args.id):parser.error("无效的图编号")
            files=[p for p in files if p.stem.startswith(args.id)]
            if len(files)!=1:parser.error("编号不存在或不唯一")
        if not files:parser.error("没有保存的图片")
        p=files[0]
        print(p.name)
        info=p.with_suffix(".json")
        if info.is_file() and not info.is_symlink():print(info.name)
    else:getattr(capture,args.action)()

if __name__=="__main__":main()
