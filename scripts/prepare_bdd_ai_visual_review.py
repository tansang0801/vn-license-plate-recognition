"""Create pixel-preserving crop proposals and evidence sheets for actual visual review."""
from pathlib import Path
import hashlib
import json
import math
from PIL import Image, ImageDraw, ImageOps

ROOT = Path('D:/TLCN/hard-cases/bdd100k-background-20261021-v001')
OUT = ROOT / 'ai-review-20261021-v001'
ART = Path(__file__).resolve().parents[1] / 'artifacts/bdd100k-ai-review-20261021-v001'


def main():
    OUT.mkdir(exist_ok=False)
    ART.mkdir(exist_ok=False)
    for name in ['crops', 'contexts', 'sheets']:
        (OUT / name).mkdir()
    selected = json.loads((ROOT / 'selected.json').read_text(encoding='utf-8'))
    overlap = {r['image_id']: bool(r['phash_review_candidates']) for r in json.loads((ROOT / 'overlap-screen.json').read_text(encoding='utf-8'))}
    protected = [ROOT/'review/manifest.json', ROOT/'review/manifest.sha256', Path('D:/app/models/detection/best.pt')]
    if (ROOT/'review/review-progress.json').exists(): protected.append(ROOT/'review/review-progress.json')
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    proposals, controls = [], []
    for source_index, row in enumerate(selected, 1):
        preds = [p for p in row['predictions'] if p['outside_annotated_vehicle_candidate']]
        if row['selection_reason'].startswith('scene_diversity'):
            controls.append({'source_index': source_index, **row})
            continue
        p = max(preds, key=lambda x:x['confidence'])
        x1,y1,x2,y2 = p['box']
        mx, my = max(4,(x2-x1)*.12), max(4,(y2-y1)*.12)
        w,h = row['width'],row['height']
        box = [max(0,math.floor(x1-mx)),max(0,math.floor(y1-my)),min(w,math.ceil(x2+mx)),min(h,math.ceil(y2+my))]
        context = [max(0,math.floor(x1-(x2-x1)*.8-30)),max(0,math.floor(y1-(y2-y1)*.8-30)),
                   min(w,math.ceil(x2+(x2-x1)*.8+30)),min(h,math.ceil(y2+(y2-y1)*.8+30))]
        data=Path(row['source_path']).read_bytes()
        assert hashlib.sha256(data).hexdigest()==row['source_sha256']
        with Image.open(row['source_path']) as raw:
            image=ImageOps.exif_transpose(raw).convert('RGB')
            assert image.size==(w,h)
            crop=image.crop(box); ctx=image.crop(context)
            number=len(proposals)+1
            name=f'{number:03d}'
            crop.save(OUT/'crops'/f'{name}.png')
            ctx.save(OUT/'contexts'/f'{name}.png')
        proposals.append({'crop_id':name,'source_index':source_index,'source_image_id':row['review_image_id'],
                          'source_name':row['name'],'source_path':row['source_path'],'source_sha256':row['source_sha256'],
                          'source_group':'bdd_'+Path(row['name']).stem.split('-')[0],
                          'crop_xyxy':box,'context_xyxy':context,'width':crop.width,'height':crop.height,
                          'crop_sha256':hashlib.sha256((OUT/'crops'/f'{name}.png').read_bytes()).hexdigest(),
                          'prediction':p,'attributes':row['attributes'],'parent_overlap_flag':overlap[row['review_image_id']],
                          'visual_verdict':'NOT_YET_VIEWED','annotation_origin':'AI','human_confirmed':False,'training_ready':False})
    assert len(proposals)==400 and len(controls)==100
    for start in range(0,400,16):
        sheet=Image.new('RGB',(2000,4*340),'#edf0ed');d=ImageDraw.Draw(sheet)
        for pos,row in enumerate(proposals[start:start+16]):
            x=(pos%4)*500;y=(pos//4)*340
            d.text((x+4,y+4),f"ID {row['crop_id']} | native {row['width']}x{row['height']}",fill='black')
            for column,folder in enumerate(['crops','contexts']):
                with Image.open(OUT/folder/f"{row['crop_id']}.png") as raw:
                    im=raw.convert('RGB')
                im=ImageOps.contain(im,(246,270),Image.Resampling.LANCZOS)
                sheet.paste(im,(x+column*250+(246-im.width)//2,y+26+(270-im.height)//2))
            d.text((x+4,y+304),'LEFT: actual crop | RIGHT: surrounding context',fill='black')
            d.text((x+4,y+321),row['source_name'],fill='black')
        sheet.save(OUT/'sheets'/f'crops-{start//16+1:02d}.jpg',quality=94)
    for start in range(0,100,20):
        sheet=Image.new('RGB',(1600,5*240),'#edf0ed');d=ImageDraw.Draw(sheet)
        for pos,row in enumerate(controls[start:start+20]):
            x=(pos%4)*400;y=(pos//4)*240
            with Image.open(row['source_path']) as raw: im=ImageOps.contain(raw.convert('RGB'),(396,210))
            sheet.paste(im,(x,y));d.text((x+3,y+212),f"Control {start+pos+1:03d} | source {row['source_index']}",fill='black')
            d.text((x+3,y+225),row['name'],fill='black')
        sheet.save(OUT/'sheets'/f'controls-{start//20+1:02d}.jpg',quality=93)
    for filename,value in [('proposals.json',proposals),('controls.json',controls),('protected-before.json',hashes)]:
        text=json.dumps(value,ensure_ascii=False,indent=2)+'\n'
        (OUT/filename).write_text(text,encoding='utf-8')
        (ART/filename).write_text(text,encoding='utf-8')
    print(json.dumps({'crop_proposals':400,'control_frames':100,'sheets':30,'output':str(OUT),'no_visual_review_claim_yet':True}))


if __name__=='__main__':main()
