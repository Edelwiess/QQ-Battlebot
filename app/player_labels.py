"""Keep the screenshot's nickname pixels; don't invent or look up account IDs."""
import numpy as np
from PIL import Image

def nickname_strip(im, scale, x0, y0, hx, hy, right):
    # On the left the nickname starts after the level badge; on the right it ends before it.
    center=(im.width/2-x0)/scale
    x1,x2=(center+6,hx-15) if right else (hx+18,center-6)
    box=(round(x0+x1*scale),round(y0+(hy-13)*scale),
         round(x0+x2*scale),round(y0+(hy+12)*scale))
    if box[0]<0 or box[1]<0 or box[2]>im.width or box[3]>im.height:
        return None
    region=im.crop(box)
    arr=np.asarray(region.convert('L'))
    dark=arr<100
    columns=np.flatnonzero(dark.sum(axis=0)>=max(2,round(scale*2)))
    if len(columns)<4 or dark.sum()<14:
        return None
    # Reject stray pixels detached from the edge where the nickname is anchored.
    lead=region.width-1-columns[-1] if right else columns[0]
    if lead>max(10,round(12*scale)):
        return None
    x1=max(0,int(columns[0])-3)
    x2=min(region.width,int(columns[-1])+4)
    return region.crop((x1,0,x2,region.height))

