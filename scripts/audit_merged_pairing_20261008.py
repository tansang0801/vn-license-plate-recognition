"""Recheck exported pairing; generate overlays without modifying sealed dataset."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import csv,hashlib,json,math
from PIL import Image,ImageDraw,ImageFont,ImageOps

ROOT=Path(r'D:\TLCN\derived\vnlp-archive9-yolo\20261007-v001')
OUT=Path('artifacts/merged-label-check-20261008-v001')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    seal=json.loads(Path('artifacts/vnlp-archive9-merge-20261007-v001/delivery-validation.json').read_text())
    assert sha(ROOT/'master_split.csv')==seal['master_sha256']
    assert sha(ROOT/'checksums.json')==seal['checksums_sha256']
    with (ROOT/'master_split.csv').open(encoding='utf-8',newline='') as f:master=list(csv.DictReader(f))
    allowed=[r for r in master if r['partition'] in ('train','validation')]
    assert len(allowed)==33665
    def check(r):
        assert r['partition']!='test'
        image,label=ROOT/r['image'],ROOT/r['label'];origin=Path(r['origin_root'])
        assert image.stem==label.stem,'STEM_PAIR_MISMATCH'
        assert sha(image)==r['image_sha256']==sha(origin/r['origin_image']),'IMAGE_BINDING'
        assert sha(label)==r['label_sha256']==sha(origin/r['origin_label']),'LABEL_BINDING'
        w,h=int(r['width']),int(r['height']);boxes=[]
        for line in label.read_text().splitlines():
            v=line.split();assert len(v)==5 and v[0]=='0'
            xc,yc,bw,bh=map(float,v[1:]);assert all(math.isfinite(x) for x in (xc,yc,bw,bh)) and bw>0 and bh>0
            box=[(xc-bw/2)*w,(yc-bh/2)*h,(xc+bw/2)*w,(yc+bh/2)*h]
            assert box[0]>=-1e-6 and box[1]>=-1e-6 and box[2]<=w+1e-6 and box[3]<=h+1e-6
            boxes.append(box)
        assert boxes
        return dict(image_id=r['image_id'],dataset=r['dataset'],partition=r['partition'],bbox_count=len(boxes),status='PASS_PAIRING_AND_GEOMETRY')
    checks=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,r in enumerate(pool.map(check,allowed),1):
            checks.append(r)
            if i%10000==0:print('Pairing source hashes rechecked',i,flush=True)
    with (OUT/'pairing-census.csv').open('w',encoding='utf-8',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(checks[0]));wr.writeheader();wr.writerows(checks)
    new=sorted([r for r in allowed if r['dataset']=='archive9'],key=lambda r:r['source_image'].lower())
    base=sorted([r for r in allowed if r['dataset']=='vnlp'],key=lambda r:hashlib.sha256(('20261008:'+r['image_id']).encode()).digest())[:24]
    selected=new+base;manifest=[]
    font=ImageFont.truetype(r'C:\Windows\Fonts\arial.ttf',16)
    small=ImageFont.truetype(r'C:\Windows\Fonts\arial.ttf',13)
    tiles=[]
    for i,r in enumerate(selected,1):
        assert r['partition']!='test'
        sid=('N' if r['dataset']=='archive9' else 'V')+f'{i if i<=len(new) else i-len(new):03d}'
        im=Image.open(ROOT/r['image']).convert('RGB');assert im.size==(int(r['width']),int(r['height']))
        boxes=[]
        for line in (ROOT/r['label']).read_text().splitlines():
            _,xc,yc,bw,bh=map(float,line.split());w,h=im.size
            boxes.append([(xc-bw/2)*w,(yc-bh/2)*h,(xc+bw/2)*w,(yc+bh/2)*h])
        tile=Image.new('RGB',(520,435),'#eeeeee');d=ImageDraw.Draw(tile)
        name=Path(r['source_image']).name if r['dataset']=='archive9' else r['image_id'][:14]
        d.text((8,4),f'{sid} {r["dataset"]}/{r["partition"]} {name}',font=font,fill='black')
        d.text((8,25),f'{im.width}x{im.height} | {len(boxes)} bbox | red = label',font=small,fill='black')
        fit=ImageOps.contain(im,(520,280),Image.Resampling.BILINEAR);ox=(520-fit.width)//2;oy=50+(280-fit.height)//2
        tile.paste(fit,(ox,oy));d=ImageDraw.Draw(tile);sx=fit.width/im.width;sy=fit.height/im.height
        for j,b in enumerate(boxes):
            rect=[ox+b[0]*sx,oy+b[1]*sy,ox+b[2]*sx,oy+b[3]*sy];d.rectangle(rect,outline='red',width=2);d.text((rect[0],max(50,rect[1]-13)),str(j+1),font=small,fill='red')
        slots=min(len(boxes),4);slot=520//slots
        for j,b in enumerate(boxes[:4]):
            margin=max(5,round(min(b[2]-b[0],b[3]-b[1])*.15))
            crop=(max(0,math.floor(b[0])-margin),max(0,math.floor(b[1])-margin),min(im.width,math.ceil(b[2])+margin),min(im.height,math.ceil(b[3])+margin))
            roi=im.crop(crop);rd=ImageDraw.Draw(roi);rd.rectangle((b[0]-crop[0],b[1]-crop[1],b[2]-crop[0],b[3]-crop[1]),outline='red',width=1)
            fitroi=ImageOps.contain(roi,(slot-8,95),Image.Resampling.NEAREST);tile.paste(fitroi,(j*slot+(slot-fitroi.width)//2,334+(95-fitroi.height)//2))
        tiles.append(tile)
        manifest.append(dict(sample_id=sid,**r,boxes_xyxy=boxes,reviewer='AI',human_verified=False,observation='PENDING_VISUAL_REVIEW'))
    sheets=[]
    # Keep added and inherited examples on separate sheets.
    for prefix,start,end in [('archive9',0,len(new)),('vnlp',len(new),len(selected))]:
        for k,pos in enumerate(range(start,end,12),1):
            batch=tiles[pos:min(pos+12,end)];canvas=Image.new('RGB',(1560,435*math.ceil(len(batch)/3)),'white')
            for j,t in enumerate(batch):canvas.paste(t,((j%3)*520,(j//3)*435))
            path=OUT/f'{prefix}-{k:02d}.png';canvas.save(path);sheets.append(str(path.resolve()))
    dump(OUT/'visual-manifest.json',manifest)
    summary=dict(status='PASS_PAIRING_AND_GEOMETRY_VISUAL_REVIEW_PENDING',checked_pairs=len(checks),bbox_count=sum(r['bbox_count'] for r in checks),
        archive9_pairs=sum(r['dataset']=='archive9' for r in checks),current_master_unchanged=True,
        exported_image_label_matches_origin=True,overlay_images_generated=len(selected),archive9_overlays=len(new),
        vnlp_seeded_sample_overlays=len(base),test_image_label_contents_read=0,sheets=sheets,semantic_human_signoff=False)
    dump(OUT/'summary.json',summary);print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
