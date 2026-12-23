"""Additional, disjoint AI review batch; original pixels and sources stay intact."""
from pathlib import Path
import hashlib, json, math, random
from collections import Counter
from PIL import Image, ImageOps, ImageDraw

PROJECT = Path(__file__).resolve().parents[1]
OLD = Path('D:/TLCN/hard-cases/bdd100k-background-20261021-v001')
OUT = Path('D:/TLCN/hard-cases/bdd100k-background-20261022-v002')
ART = PROJECT/'artifacts/bdd100k-extra300-20261022-v002'

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def group(r): return 'bdd_'+Path(r['name']).stem.split('-')[0]
def intersect(a,b): return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
def box_for(b,w,h,pad=.12):
    x,y,z,t=b;dx=max(4,(z-x)*pad);dy=max(4,(t-y)*pad)
    return [max(0,math.floor(x-dx)),max(0,math.floor(y-dy)),min(w,math.ceil(z+dx)),min(h,math.ceil(t+dy))]

def main():
    OUT.mkdir(exist_ok=False); ART.mkdir(exist_ok=False)
    for d in ['crops','contexts','sheets']: (OUT/d).mkdir()
    previous=json.loads((OLD/'selected.json').read_text(encoding='utf-8'))
    used={group(r) for r in previous}
    rows=[json.loads(s) for s in (PROJECT/'artifacts/bdd100k-mining-20261021-v001/inference.jsonl').read_text().splitlines()]
    rows=[r for r in rows if group(r) not in used]
    rng=random.Random(20261022);rng.shuffle(rows)
    picked=[]
    # Prediction crops are suspected errors, never presumed false positives.
    for r in sorted(rows,key=lambda r:max([p['confidence'] for p in r['predictions'] if p['outside_annotated_vehicle_candidate']]+[0]),reverse=True):
        preds=[p for p in r['predictions'] if p['outside_annotated_vehicle_candidate']]
        for p in sorted(preds,key=lambda p:p['confidence'],reverse=True):
            b=box_for(p['box'],r['width'],r['height'])
            if b[2]-b[0]>=40 and b[3]-b[1]>=30 and (b[2]-b[0])*(b[3]-b[1])<r['width']*r['height']*.25:
                picked.append((r,b,'model_suspected_false_positive',p));used.add(group(r));break
    prediction_count=len(picked)
    # Additional ordinary backgrounds, explicitly distinct from model-mined errors.
    for kind,target in [('traffic_sign_or_light',160),('upper_scene',64),('road',64)]:
        count=0
        for r in rows:
            if group(r) in used or r['attributes'].get('weather')=='snowy': continue
            w,h=r['width'],r['height'];vehicles=[o['box'] for o in r['objects'] if o['category'] not in ['traffic sign','traffic light']]
            if kind=='traffic_sign_or_light':
                choices=[box_for(o['box'],w,h,.20) for o in r['objects'] if o['category'] in ['traffic sign','traffic light']]
                choices.sort(key=lambda b:(b[2]-b[0])*(b[3]-b[1]),reverse=True)
            elif kind=='upper_scene':
                choices=[[0,40,320,280],[960,40,1280,280],[420,20,860,240]]
            else: choices=[[320,520,960,720],[0,500,360,720],[920,500,1280,720]]
            for b in choices:
                if b[2]-b[0]<48 or b[3]-b[1]<40: continue
                # Margin prevents accidental inclusion of plate-bearing vehicle edges.
                if any(intersect(b,box_for(v,w,h,.12)) for v in vehicles): continue
                picked.append((r,b,kind,None));used.add(group(r));count+=1;break
            if count>=target: break
        assert count==target,(kind,count)
    proposals=[]
    for r,b,kind,p in picked:
        assert sha(r['source_path'])==r['source_sha256']
        ctx=box_for(b,r['width'],r['height'],.8)
        with Image.open(r['source_path']) as im:
            rgb=ImageOps.exif_transpose(im).convert('RGB');crop=rgb.crop(b);context=rgb.crop(ctx)
        cid=f'{len(proposals)+1:03d}';crop.save(OUT/'crops'/f'{cid}.png');context.save(OUT/'contexts'/f'{cid}.png')
        proposals.append({'crop_id':cid,'source_name':r['name'],'source_path':r['source_path'],
            'source_sha256':r['source_sha256'],'source_pixel_sha256':r['pixel_sha256'],'source_group':group(r),
            'crop_xyxy':b,'context_xyxy':ctx,'width':crop.width,'height':crop.height,'crop_sha256':sha(OUT/'crops'/f'{cid}.png'),
            'proposal_kind':kind,'prediction':p,'attributes':r['attributes'],'human_confirmed':False,'training_ready':False})
    for start in range(0,len(proposals),16):
        sheet=Image.new('RGB',(2000,1360),'#edf0ed');d=ImageDraw.Draw(sheet)
        for pos,r in enumerate(proposals[start:start+16]):
            x=(pos%4)*500;y=(pos//4)*340
            d.text((x+4,y+4),f"{r['crop_id']} | {r['width']}x{r['height']} | {r['proposal_kind']}",fill='black')
            for col,folder in enumerate(['crops','contexts']):
                with Image.open(OUT/folder/f"{r['crop_id']}.png") as im: thumb=ImageOps.contain(im.convert('RGB'),(246,290))
                sheet.paste(thumb,(x+col*250+(246-thumb.width)//2,y+25+(290-thumb.height)//2))
            d.text((x+4,y+322),'LEFT crop / RIGHT context',fill='black')
        sheet.save(OUT/'sheets'/f'{start//16+1:02d}.jpg',quality=95)
    protected=[OLD/'selected.json',OLD/'review/manifest.json',OLD/'ai-review-20261021-v001/visual-decisions.json',OLD/'ai-review-20261021-v001/ai-negative-candidates/manifest.json',Path('D:/app/models/detection/best.pt')]
    if (OLD/'review/review-progress.json').exists(): protected.append(OLD/'review/review-progress.json')
    save(OUT/'protected-before.json',{str(p):sha(p) for p in protected})
    save(OUT/'proposals.json',proposals);save(ART/'proposals.json',proposals)
    save(OUT/'preparation.json',{'proposed':len(proposals),'by_kind':dict(Counter(r['proposal_kind'] for r in proposals)),
         'previous_500_source_groups_excluded':True,'source_inference_reused':True,'new_inference':False,'visual_review_complete':False})
    print((OUT/'preparation.json').read_text())

if __name__=='__main__': main()
