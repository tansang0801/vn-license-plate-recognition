"""Reserve daylight crops to replace uncertain and overlap-flagged candidates."""
import json,random
import numpy as np
from PIL import Image,ImageOps,ImageDraw
from prepare_bdd_extra300 import PROJECT,OLD,OUT,sha,save,group,box_for,intersect

def main():
    root=OUT/'round2';root.mkdir(exist_ok=False)
    for folder in ['crops','contexts','sheets']:(root/folder).mkdir()
    used={r['source_group'] for r in json.loads((OUT/'proposals.json').read_text())}
    used.update(group(r) for r in json.loads((OLD/'selected.json').read_text()))
    rows=[json.loads(s) for s in (PROJECT/'artifacts/bdd100k-mining-20261021-v001/inference.jsonl').read_text().splitlines()]
    random.Random(20261023).shuffle(rows)
    proposals=[]
    for kind in ['day_sign','day_upper_scene','day_road']:
        count=0
        for r in rows:
            if group(r) in used or r['attributes'].get('timeofday')!='daytime' or r['attributes'].get('weather')=='snowy':continue
            vehicles=[box_for(o['box'],1280,720,.18) for o in r['objects'] if o['category'] not in ['traffic sign','traffic light']]
            if kind=='day_sign':
                choices=[box_for(o['box'],1280,720,.20) for o in r['objects'] if o['category'] in ['traffic sign','traffic light']]
                choices.sort(key=lambda b:(b[2]-b[0])*(b[3]-b[1]),reverse=True)
            elif kind=='day_upper_scene':choices=[[0,80,360,330],[920,80,1280,330],[360,40,920,270]]
            else:choices=[[180,390,600,570],[680,390,1100,570],[300,430,980,610],[0,330,300,580],[980,330,1280,580]]
            for b in choices:
                if b[2]-b[0]<75 or b[3]-b[1]<60 or any(intersect(b,v) for v in vehicles):continue
                assert sha(r['source_path'])==r['source_sha256']
                with Image.open(r['source_path']) as im:rgb=ImageOps.exif_transpose(im).convert('RGB');crop=rgb.crop(b)
                a=np.asarray(crop);gray=np.asarray(crop.convert('L'))
                if gray.std()<23 or (gray>245).mean()>.70:continue
                cid=f"E{len(proposals)+1:03d}";ctx=box_for(b,1280,720,.8)
                crop.save(root/'crops'/f'{cid}.png');rgb.crop(ctx).save(root/'contexts'/f'{cid}.png')
                proposals.append({'crop_id':cid,'source_name':r['name'],'source_path':r['source_path'],
                    'source_sha256':r['source_sha256'],'source_pixel_sha256':r['pixel_sha256'],'source_group':group(r),
                    'crop_xyxy':b,'context_xyxy':ctx,'width':crop.width,'height':crop.height,
                    'crop_sha256':sha(root/'crops'/f'{cid}.png'),'proposal_kind':kind,'prediction':None,
                    'attributes':r['attributes'],'human_confirmed':False,'training_ready':False})
                used.add(group(r));count+=1;break
            if count==32:break
        assert count==32,(kind,count)
    save(root/'proposals.json',proposals)
    for start in range(0,len(proposals),16):
        sheet=Image.new('RGB',(2000,1360),'#edf0ed');d=ImageDraw.Draw(sheet)
        for pos,r in enumerate(proposals[start:start+16]):
            x=(pos%4)*500;y=(pos//4)*340;d.text((x+4,y+4),f"{r['crop_id']} | {r['width']}x{r['height']} | {r['proposal_kind']}",fill='black')
            for col,folder in enumerate(['crops','contexts']):
                with Image.open(root/folder/f"{r['crop_id']}.png") as im:thumb=ImageOps.contain(im.convert('RGB'),(246,290))
                sheet.paste(thumb,(x+col*250+(246-thumb.width)//2,y+25+(290-thumb.height)//2))
            d.text((x+4,y+322),'LEFT crop / RIGHT context',fill='black')
        sheet.save(root/'sheets'/f'{start//16+1:02d}.jpg',quality=95)
    print('Round2 proposals',len(proposals))

if __name__=='__main__':main()
