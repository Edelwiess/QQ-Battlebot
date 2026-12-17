"""Independent final-glyph stroke check for conflicting battle 13/15 levels."""
import numpy as np

def _run_len(mask):
    start=0
    best=(0,0,0)
    for y,p in enumerate((*mask,False)):
        if not p:
            if y-start>best[0]:
                best=y-start,start,y
            start=y+1
    return best

def stroke_vote(patch):
    """A 3 has the upper connector on the right; a 5 has it on the left.
    Both should have a right-hand lower bowl. Use '1' as a baseline ruler.
    Return no vote if the leading stroke or upper/lower zones are ambiguous.
    """
    a=np.asarray(patch,dtype=np.float32)
    if a.shape!=(32,80):return None
    # Constrain the search to the leading 1; avoid outline/background outside.
    heads=[]
    for x in range(53,65):
        col=a[4:25,x]
        hi=float(np.percentile(col,80)); low=float(np.percentile(col,22))
        if hi<116 or hi-low<38: continue
        n,y0,y1=_run_len(col>=max(99,low+.48*(hi-low)))
        if not (10<=n<=18 and 0<y0<10 and y1<21):continue
        heads.append((n,hi-low,hi,x,y0+4,y1+4))
    if not heads:return None
    n,contrast,hi,x,y0,y1=max(heads,key=lambda v:(v[0],v[1],v[2]))
    h=y1-y0
    def avg(y_start,y_end,xs,xe):
        sl=a[y0+round(h*y_start):y0+round(h*y_end),x+xs:x+xe]
        return float(np.percentile(sl,80))
    # At around 30% of the glyph height, compare the ends of the upper bowl.
    # Compare the middle of the lower bowl separately as a quality gate.
    u_left=avg(.19,.41,5,9); u_right=avg(.19,.41,11,15)
    l_left=avg(.60,.80,5,9); l_right=avg(.60,.80,11,15)
    if l_right-l_left<25 or l_right<112:return None
    delta=u_right-u_left
    if abs(delta)<30 or max(u_right,u_left)<106:return None
    return (13 if delta>0 else 15),delta
