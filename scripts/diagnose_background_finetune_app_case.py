"""Read-only replay of one saved real app case; no training or config mutation."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import torch

APP=Path('D:/app');ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(APP))
from workers.detection_worker import DetectionWorker,single_class_nms
from core.image_ops import prepare_detection_tensor
from ultralytics.utils.nms import non_max_suppression

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    torch.set_num_threads(2)
    out=ROOT/'artifacts/background-realcase-diagnostic-20261025-v001';out.mkdir(exist_ok=True)
    source=APP/'outputs/20261025-143604-847bed46/image-001/source-rgb.npy'
    rgb=np.load(source,allow_pickle=False)
    checkpoints={'initial':Path('D:/TLCN/notebook/background-finetune-20261023-v001/best.pt'),
                 'finetuned_best':APP/'models/detection/best.pt'}
    assert sha(checkpoints['initial'])=='0ddd9fb2d951204ba73bc02fea7c754c7815e82a2db6c89dc93b42c295f5acc3'
    assert sha(checkpoints['finetuned_best'])=='7e861ab33804f2c588a08e915dfc61a479be730f0c89b482f20bcc00aa67a00f'
    protected={str(p):sha(p) for p in [*checkpoints.values(),APP/'app_config.json']}
    records=[];parity=[]
    for name,path in checkpoints.items():
        worker=DetectionWorker(checkpoint=path,device='cpu');state=worker.initialize()
        assert state['status']=='ready'
        for size in [640,960]:
            tensor=torch.from_numpy(prepare_detection_tensor(rgb,(size,size))[0]).unsqueeze(0)
            with torch.inference_mode():
                raw=worker.model(tensor)
                actual=single_class_nms(raw,dict(prediction_confidence_floor=.001,nms_iou=.7,max_det=300))[0]
                canonical=non_max_suppression(raw,conf_thres=.001,iou_thres=.7,nc=1,max_det=300)[0]
            assert actual.shape==canonical.shape
            assert torch.allclose(actual,canonical,rtol=0,atol=1e-5)
            parity.append(dict(model=name,input=size,predictions=len(actual),canonical_nms_match=True))
        for profile in ['standard640','standard960','tiled640']:
            result=worker.handle_predict(dict(rgb_path=str(source),conf=.25,iou=.7,max_det=300,inference_profile=profile))
            counts={str(t):sum(r['confidence']>=t for r in result['detections']) for t in [.25,.3,.35,.4,.5]}
            records.append(dict(model=name,profile=profile,checkpoint_sha256=sha(path),
                                threshold_candidate_counts=counts,result=result))
            print(name,profile,counts,flush=True)
        del worker
    for p,digest in protected.items():assert sha(p)==digest
    # Saved runs identify the exact deployed checkpoint, not just a file currently on disk.
    cached=[]
    for run,profile in [('20261025-143604-847bed46','standard640'),('20261025-143624-fb491779','tiled640')]:
        base=APP/'outputs'/run
        status=json.loads((base/'model_status.json').read_text())
        assert status['detection']['sha256']==protected[str(checkpoints['finetuned_best'])]
        prior=json.loads((base/'results.json').read_text())['results'][0]['plates']
        replay=next(r['result']['detections'] for r in records if r['model']=='finetuned_best' and r['profile']==profile)
        assert len(prior)==len(replay)
        for a,b in zip(prior,replay):
            assert np.allclose(a['box_xyxy'],b['box_xyxy'],atol=.01,rtol=0)
            assert abs(a['detection_conf']-b['confidence'])<1e-5
        cached.append(dict(run=run,profile=profile,deployed_sha_verified=True,replay_matches=True))
    result=dict(source=str(source),source_shape=list(rgb.shape),source_sha256=sha(source),
                records=records,canonical_nms_parity=parity,saved_app_replay=cached,
                unchanged_protected_files=protected,local_training_optimizer_updates=0,
                scope='One real image; candidate counts are not TP/FP labels. No model/config changes.')
    (out/'diagnostic.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('PASS: canonical NMS parity, cached app replay, protected files unchanged.',flush=True)

if __name__=='__main__':main()
