"""Cache real detector outputs for review and later fixed-threshold scoring, no labels."""
from pathlib import Path
import argparse,json,sys,time,hashlib
import numpy as np
from PIL import Image
from scripts.fullframe_campaign import DEFAULT_ROOT
from scripts.hard_case_review import HardCaseStore,atomic,digest

ROOT=Path(__file__).resolve().parents[1];APP=Path('D:/app')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=DEFAULT_ROOT)
    p.add_argument('--profiles',nargs='+',choices=['standard640','standard960','tiled640'],default=['standard640'])
    args=p.parse_args();store=HardCaseStore(args.root);cache_path=args.root/'predictions.json'
    models={'initial':Path('D:/TLCN/notebook/background-finetune-20261023-v001/best.pt'),
            'finetuned_best':APP/'models/detection/best.pt'}
    expected={'initial':'0ddd9fb2d951204ba73bc02fea7c754c7815e82a2db6c89dc93b42c295f5acc3',
              'finetuned_best':'7e861ab33804f2c588a08e915dfc61a479be730f0c89b482f20bcc00aa67a00f'}
    for k,v in models.items():assert digest(v.read_bytes())==expected[k],f'Wrong model: {v}'
    cache=json.loads(cache_path.read_text(encoding='utf-8')) if cache_path.exists() else dict(
        schema='fullframe-predictions/1',models=expected,profiles=args.profiles,predictions={},
        confidence_floor=.01,nms_iou=.7,matching_iou=.5,labels_promoted=False)
    assert cache['models']==expected and cache['profiles']==args.profiles,'Cache configuration changed'
    sys.path.insert(0,str(APP))
    from workers.detection_worker import DetectionWorker
    from workers.runtime import versions
    cache['environment']=versions('detection')
    scratch=args.root/'prediction-input.npy';started=time.perf_counter()
    before=digest((args.root/'review-progress.json').read_bytes()) if (args.root/'review-progress.json').exists() else None
    for name,path in models.items():
        worker=DetectionWorker(path,device='cpu');state=worker.initialize();assert state['status']=='ready'
        for i,row in enumerate(store.rows,1):
            per=cache['predictions'].setdefault(row['image_id'],{}).setdefault(name,{})
            todo=[profile for profile in args.profiles if profile not in per]
            if todo:
                with Image.open(args.root/row['relative_path']) as im:rgb=np.asarray(im.convert('RGB'))
                np.save(scratch,rgb,allow_pickle=False)
                for profile in todo:
                    result=worker.handle_predict(dict(rgb_path=str(scratch),conf=.01,iou=.7,max_det=300,inference_profile=profile))
                    per[profile]=dict(image_sha256=row['image_sha256'],checkpoint_sha256=expected[name],
                        boxes=[dict(box=d['box_clipped_xyxy'],confidence=d['confidence']) for d in result['detections']],
                        latency_ms=result['latency_ms'],inference_details=result['inference_details'])
                atomic(cache_path,cache)
            if i%10==0 or i==len(store.rows):print(f'{name}: {i}/{len(store.rows)} images',flush=True)
        del worker
    # Suggestions are visually distinct and cannot silently become reviewed labels.
    for row in store.rows:
        for model in models:
            for profile in args.profiles:
                key=f'{model}/{profile}'
                row['suggestions']=[s for s in row['suggestions'] if s['profile']!=key]
                pred=cache['predictions'][row['image_id']][model][profile]
                row['suggestions'].append(dict(profile=key,checkpoint_sha256=expected[model],confidence=.25,
                    run_id='fullframe-intake-20261025',boxes=[b for b in pred['boxes'] if b['confidence']>=.25]))
    store.save_manifest()
    after=digest((args.root/'review-progress.json').read_bytes()) if (args.root/'review-progress.json').exists() else None
    assert before==after,'Review decisions changed during prediction cache'
    for k,v in models.items():assert digest(v.read_bytes())==expected[k]
    receipt=dict(images=len(store.rows),models=expected,profiles=args.profiles,seconds=time.perf_counter()-started,
        labels_promoted=False,review_decisions_unchanged=True,local_optimizer_updates=0,
        manifest_sha256=digest((args.root/'manifest.json').read_bytes()))
    atomic(args.root/'prediction-receipt.json',receipt)
    print(json.dumps(receipt,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
