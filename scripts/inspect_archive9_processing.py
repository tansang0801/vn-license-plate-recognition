from pathlib import Path
import json, math
from collections import defaultdict
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(r'C:\Users\PC\Downloads\archive (9)\vn_license_plate')
OUT=Path('artifacts/archive9-processing-20261007-v001');OUT.mkdir(exist_ok=True,parents=True)
inventory=json.loads(Path('artifacts/dataset-candidate-archive9-20261007/train-valid-inventory.json').read_text(encoding='utf-8'))
dups=defaultdict(list)
for r in inventory:dups[r['sha256']].append(r)
data=[]
for rs in dups.values():
    if len(rs)<2:continue
    boxes=[]
    for r in rs:
        w,h=r['shape_wh'];raw=(ROOT/r['split']/'labels'/(Path(r['filename']).stem+'.txt')).read_text(encoding='utf-8-sig')
        vals=[list(map(float,s.split())) for s in raw.splitlines() if s.strip()]
        boxes.append(sorted([[(v[1]-v[3]/2)*w,(v[2]-v[4]/2)*h,(v[1]+v[3]/2)*w,(v[2]+v[4]/2)*h] for v in vals]))
    spread=max(max(abs(a-b) for a,b in zip(x,y)) for bs in boxes for x,y in zip(boxes[0],bs)) if len({len(b) for b in boxes})==1 else None
    data.append({'files':[r['split']+'/'+r['filename'] for r in rs],'box_counts':[len(b) for b in boxes],'max_delta_px_sorted_pair':spread})
(OUT/'duplicate-label-comparison.json').write_text(json.dumps(data,indent=2),encoding='utf-8')
print('Duplicate label max deltas',[(r['files'],r['max_delta_px_sorted_pair']) for r in data if r['max_delta_px_sorted_pair'] is None or r['max_delta_px_sorted_pair']>5])
font=ImageFont.truetype(r'C:\Windows\Fonts\arial.ttf',13)
Q=Path('docs/chat-luong-du-lieu-nguon-archive9-2026-10-07/ket-qua-review.json')
S={r['sample_id']:r for r in json.loads(Q.read_text(encoding='utf-8'))}
regions={'A021':(600,220,740,360),'A082':(370,130,450,220),'A029':(0,390,280,790),'A064':(0,200,230,550),'A111':(1460,340,1710,510),'A113':(1610,250,1910,430)}
for sid,box in regions.items():
    im=Image.open(ROOT/S[sid]['relative_path']).convert('RGB');crop=im.crop(box);d=ImageDraw.Draw(crop)
    step=20 if crop.width>150 else 10
    for x in range(math.ceil(box[0]/step)*step,box[2],step):
        d.line((x-box[0],0,x-box[0],crop.height),fill=(100,100,100),width=1);d.text((x-box[0]+2,0),str(x),font=font,fill='red')
    for y in range(math.ceil(box[1]/step)*step,box[3],step):
        d.line((0,y-box[1],crop.width,y-box[1]),fill=(100,100,100),width=1);d.text((0,y-box[1]+1),str(y),font=font,fill='red')
    scale=min(4,800/crop.width);crop.resize((round(crop.width*scale),round(crop.height*scale)),Image.Resampling.NEAREST).save(OUT/(sid+'-coordinate-grid.png'))
