"""Exercise the actual app worker on diagnostic images; no ground-truth accuracy claims."""
from pathlib import Path
from copy import deepcopy
import sys, json, hashlib, time
import numpy as np
from PIL import Image, ImageDraw, ImageFont

APP = Path('D:/app')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
from config import load_settings
from pipeline.service import ModelService

OUT = APP / 'outputs/tiled-inference-update-20261013/real-image-comparison'
OUT.mkdir(parents=True, exist_ok=False)
reference = json.loads((ROOT/'artifacts/app-detection-quality-20261012-v001/verification.json').read_text(encoding='utf-8'))
cases = [{'name': c['id'], 'source': c['source'], 'reference': c['predictions']['new']} for c in reference['cases']]
cases.append({'name':'synthetic-street','source':str(ROOT/'artifacts/synthetic-detection-challenge-20261013-side-v001/hard-street.png'), 'reference':None})
settings = deepcopy(load_settings()); settings['detection']['device']='cpu'
service = ModelService(settings)
status=service.load('detection'); assert status['checkpoint_loaded']
font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',18)
records=[]

def overlay(rgb, preds, title):
    scale=min(1000/rgb.width, 650/rgb.height,1)
    image=rgb.resize((round(rgb.width*scale),round(rgb.height*scale)))
    out=Image.new('RGB',(image.width,image.height+40),'#f3f5f8');out.paste(image,(0,40))
    draw=ImageDraw.Draw(out);draw.text((6,6),title,font=font,fill='black')
    for p in preds:
        box=np.asarray(p['box_clipped_xyxy'])*scale;box[[1,3]]+=40
        draw.rectangle(box.tolist(),outline='#00ff70',width=3)
        draw.text((box[0],max(40,box[1]-20)),f"#{p['detection_id']} {p['confidence']:.3f}",font=font,fill='#00ff70',stroke_width=1,stroke_fill='black')
    return out

try:
    for case in cases:
        path=Path(case['source']); before=hashlib.sha256(path.read_bytes()).hexdigest()
        rgb=Image.open(path).convert('RGB'); record={'name':case['name'],'source':str(path),'source_sha256':before,'variants':{}}
        panels=[]
        for profile in ('standard640','standard960','tiled640'):
            result=service.predict('detection',{'image_path':str(path),'inference_profile':profile,'conf':.25,'iou':.7,'max_det':300})
            record['variants'][profile]=result
            if profile=='standard640' and case['reference']:
                def array(r):return np.asarray([[*d['box_clipped_xyxy'],d['confidence']] for d in r['detections']]).reshape(-1,5)
                a,b=array(result),array(case['reference'])
                assert a.shape==b.shape and np.allclose(a,b,atol=1e-3,rtol=0),case['name']
                record['baseline640_parity']=True
            image=overlay(rgb,result['detections'],f"{case['name']} | {profile} | {result['plate_count']} boxes")
            image.save(OUT/f"{case['name']}-{profile}.png")
            image.thumbnail((600,430))
            panel=Image.new('RGB',(600,450),'#f3f5f8');panel.paste(image,(0,0));panels.append(panel)
            if profile=='tiled640':
                preds=result['detections']; columns=4
                crops=Image.new('RGB',(800,max(1,(len(preds)+columns-1)//columns)*200),'#f3f5f8')
                d=ImageDraw.Draw(crops)
                for i,p in enumerate(preds):
                    crop=rgb.crop(p['crop_xyxy']);crop.thumbnail((190,165))
                    x=(i%columns)*200;y=(i//columns)*200
                    crops.paste(crop,(x,y));d.text((x,y+170),f"#{p['detection_id']} {p['confidence']:.3f}",font=font,fill='black')
                crops.save(OUT/f"{case['name']}-tiled-crops.png")
        montage=Image.new('RGB',(1800,450),'#f3f5f8')
        for i,panel in enumerate(panels):montage.paste(panel,(i*600,0))
        montage.save(OUT/f"{case['name']}-comparison.png")
        assert hashlib.sha256(path.read_bytes()).hexdigest()==before
        records.append(record)
        (OUT/'results.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
        print(case['name'],[(k,v['plate_count'],v['inference_details']['forward_count'],round(v['latency_ms'])) for k,v in record['variants'].items()],flush=True)
    report={'model':status,'diagnostic_image_count':len(records),'reference_parity_all':all(r.get('baseline640_parity',True) for r in records),
            'forward_count':sum(v['inference_details']['forward_count'] for r in records for v in r['variants'].values()),
            'manual_vehicle_crop':False,'tiling_config':settings['detection']['tiling'],
            'formal_accuracy_evaluated':False,'test_dataset_reads':0,'train':False,'image_source_hashes_unchanged':True,
            'timing_note':'One CPU observation per image/profile; no warmup, excludes model load; not throughput benchmark.'}
    (OUT/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
finally:service.close()
