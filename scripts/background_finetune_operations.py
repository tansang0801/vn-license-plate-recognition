"""Function templates compiled into the isolated versioned Colab helper.

Not imported directly: globals are provided by colab_background_finetune.py.
"""
def stage(archive,dest,local_zip,kind='combined'):
    archive,dest,local_zip=map(Path,(archive,dest,local_zip))
    require(archive.is_file(),f'ARCHIVE_NOT_FOUND: {archive}; kiểm tài khoản Drive và Copy path.')
    local_zip.parent.mkdir(parents=True,exist_ok=True);dest.parent.mkdir(parents=True,exist_ok=True)
    if not local_zip.is_file() or sha256(local_zip)!=binding.ZIP_SHA:
        require(shutil.disk_usage(local_zip.parent).free>archive.stat().st_size*2.3,'DISK_SPACE')
        atomic_copy(archive,local_zip)
    require(sha256(local_zip)==binding.ZIP_SHA,'DATASET_ZIP_HASH')
    marker=dest/'stage-complete.json'
    if dest.exists():
        require(marker.is_file() and json.loads(marker.read_text())['archive_sha256']==binding.ZIP_SHA,'PARTIAL_STAGE: chọn DATA_ROOT mới, không giải nén đè.')
        return dest
    with zipfile.ZipFile(local_zip) as z:
        names=z.namelist();require(len(names)==len(set(names)),'DUPLICATE_ZIP_ENTRY')
        raw=z.read('checksums.json');require(hashlib.sha256(raw).hexdigest()==binding.CHECKSUMS_SHA,'CHECKSUMS_BINDING')
        checks=json.loads(raw);require(set(names)==set(checks)|{'checksums.json'},'ZIP_ALLOWLIST')
        require(hashlib.sha256(z.read('dataset-contract.json')).hexdigest()==binding.CONTRACT_SHA,'CONTRACT_BINDING')
        for info in z.infolist():
            base.safe_relative(info.filename)
            require('/test/' not in info.filename and not info.is_dir() and (info.external_attr>>16)&0o170000!=0o120000,'ZIP_TEST_LINK_OR_DIRECTORY')
        require(shutil.disk_usage(dest.parent).free>sum(i.file_size for i in z.infolist())*1.15,'DISK_SPACE')
        dest.mkdir()
        for i,info in enumerate(z.infolist(),1):
            path=dest/info.filename;path.parent.mkdir(parents=True,exist_ok=True)
            with z.open(info) as src,path.open('xb') as dst:shutil.copyfileobj(src,dst,1048576)
            if i%15000==0:print('Extracted files:',i,flush=True)
    json_write(marker,{'archive_sha256':binding.ZIP_SHA})
    return dest

def prepare_context(root,work,config):
    root,work=Path(root).resolve(),Path(work).resolve()
    require(not root.is_relative_to(work) and not work.is_relative_to(root),'WORK_ROOT_MUST_BE_SEPARATE')
    require(sha256(root/'checksums.json')==binding.CHECKSUMS_SHA,'CHECKSUMS_BINDING')
    require(sha256(root/'dataset-contract.json')==binding.CONTRACT_SHA,'CONTRACT_BINDING')
    contract=json.loads((root/'dataset-contract.json').read_text())
    require(sha256(root/'master_split.csv')==contract['master_sha256'],'MASTER_BINDING')
    require(sha256(root/'source-provenance.json')==contract['source_provenance_sha256'],'PROVENANCE_BINDING')
    for rel in base.SEALED:
        if rel.startswith('runtime/'):
            require(sha256(root/rel)==base.SEALED[rel],'ADAPTER_BINDING')
    require(config['cohort']=='merged' and config['model']=='yolo11n.pt' and config['imgsz']==640,'MODEL_COHORT_SIZE')
    require(config['nbs']==config['batch'] and config['supplement_repeat']==1,'SAMPLING_CONTRACT')
    aug.aug_config(config)
    rows=base.read_rows(root);parts={p:[r for r in rows if r['partition']==p] for p in contract['counts']}
    require({k:len(v) for k,v in parts.items()}==contract['counts'],'DATASET_COUNTS')
    ids=set();paths=set();groups={};image_splits={}
    for r in rows:
        require(r['image_id'] not in ids,'ID_DUPLICATE');ids.add(r['image_id'])
        require(r['image_id']!='hc20261016v2_img_ace47905dc39f4de45f9364849fd6d25','KNOWN_MISLABEL_REINTRODUCED')
        for key in ['image','label']:
            base.safe_relative(r[key]);require(r[key] not in paths,'PATH_DUPLICATE');paths.add(r[key])
        for field,index in [('group_id',groups),('image_sha256',image_splits)]:
            require(index.setdefault(r[field],r['partition'])==r['partition'],'CROSS_SPLIT_GROUP_OR_IMAGE')
    work.mkdir(parents=True,exist_ok=True)
    with (root/'qa/partial-plate-review-queue.csv').open(encoding='utf-8-sig') as stream:
        queue=list(csv.DictReader(stream))
    ctx=dict(root=root,work=work,config=deepcopy(config),all_rows=rows,
        rows={p:parts[p] for p in ['train','validation']},counts=contract['counts'],contract=contract,
        supplement_rows=[r for r in parts['train'] if r['dataset']=='reviewed_hardcases'],
        background_train_rows=[r for r in parts['train'] if r['dataset']=='bdd_ai_background'],
        background_holdout_rows=parts['background_holdout'],
        negative_ids={r['image_id'] for r in rows if r['dataset']=='bdd_ai_background'},
        qa_root=root/'qa',queue=queue,
        integration_audit={'dataset_contract':contract,'AI_background_labels':True,'test_payload_reads':0})
    require(len(ctx['supplement_rows'])==208 and len(ctx['background_train_rows'])==435 and len(ctx['queue'])==26,'COHORT_COUNTS')
    for p in ['train','validation']:
        (work/f'{p}.txt').write_text('\n'.join(str(base.payload_path(root,r,'image')) for r in parts[p])+'\n',encoding='utf-8')
    ctx['yaml']=work/'train-val.yaml'
    ctx['yaml'].write_text(yaml.safe_dump(dict(path=str(root),train=str(work/'train.txt'),val=str(work/'validation.txt'),nc=1,names=['plate']),sort_keys=False),encoding='utf-8')
    attach_adapter(root)
    json_write(work/'dataset-contract.json',contract)
    atomic_copy(root/'source-provenance.json',work/'source-provenance.json')
    json_write(work/'sampling.json',dict(method='one deterministic shuffled pass per epoch; no replacement',
        positive_train=30150,positive_supplement=208,background_train=435,background_holdout=109,
        unique_train=30585,background_fraction=435/30585,negative_oversample=1,
        note='Holdout never sampled for training or old positive validation; no hidden repetitions.'))
    json_write(work/'augmentation-config.json',dict(profile='B',geometry=aug.aug_config(config),
        brightness='sealed V gain0.8-1.2 on train only',negative_policy='same geometry/brightness; empty target remains empty'))
    return ctx

def validate_merged_membership(ctx):
    require(len(ctx['rows']['validation'])==3723,'VALIDATION_COUNTS')
    hold={r['image_id'] for r in ctx['background_holdout_rows']}
    require(not hold&{r['image_id'] for r in ctx['rows']['train']},'NEGATIVE_HOLDOUT_LEAK')

def audit_inputs(ctx,full_hash=True,sample_n=48):
    require(full_hash is True,'FULL_HASH_REQUIRED')
    checks=json.loads((ctx['root']/'checksums.json').read_text())
    for i,(rel,digest) in enumerate(checks.items(),1):
        base.safe_relative(rel);require('/test/' not in rel,'TEST_PAYLOAD_FORBIDDEN')
        require(sha256(ctx['root']/rel)==digest,'INPUT_HASH:'+rel)
        if i%15000==0:print('File hashes:',i,flush=True)
    rr=ctx['rows']['train']+ctx['rows']['validation']+ctx['background_holdout_rows'];bbox=0;negative=0
    for i,r in enumerate(rr,1):
        path=background_path(ctx,r,'image') if r['dataset']=='bdd_ai_background' else base.payload_path(ctx['root'],r,'image')
        rgb=cv2.imdecode(np.frombuffer(path.read_bytes(),np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
        require(rgb is not None and rgb.shape[:2]==(int(r['height']),int(r['width'])),'DECODE_DIMENSIONS')
        bbox+=len(base.label_boxes(ctx,r));negative+=r['dataset']=='bdd_ai_background'
        if i%5000==0:print('Decoded pairs:',i,flush=True)
    require(len(rr)==34417 and bbox==34438 and negative==544,'AUDIT_COUNTS')
    validate_merged_membership(ctx)
    result=dict(pairs=len(rr),bbox_count=bbox,negative_images=negative,background_train=435,background_holdout=109,
        validation=3723,positive_train=30150,test_payload_reads=0,full_hash=True,semantic_status='AI backgrounds; original QA flags retained')
    json_write(ctx['work']/'input-audit.json',result);return result

def background_path(ctx,row,key):
    # Deny test before any stat/resolve/read, even for forged dataset metadata.
    require(row['partition'] in ['train','background_holdout'],'BACKGROUND_SPLIT')
    require(row['dataset']=='bdd_ai_background' and row['image_id'] in ctx['negative_ids'],'BACKGROUND_ALLOWLIST')
    if row['partition']=='train':return base.payload_path(ctx['root'],row,key)
    rel=base.safe_relative(row[key]);role='images' if key=='image' else 'labels'
    require(rel.startswith(f'background_holdout/{role}/'),'HOLDOUT_PATH')
    path=ctx['root']/rel;require(path.resolve().is_relative_to(ctx['root'].resolve()),'HOLDOUT_ESCAPE');return path

def sample_background(ctx,row,epoch=0,draw=0):
    path=background_path(ctx,row,'image');base.label_boxes(ctx,row)
    require(sha256(path)==row['image_sha256'],'BACKGROUND_IMAGE_HASH')
    bgr=cv2.imdecode(np.frombuffer(path.read_bytes(),np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    require(bgr is not None and bgr.shape[:2]==(int(row['height']),int(row['width'])),'BACKGROUND_DECODE')
    rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);h,w=rgb.shape[:2];empty=np.empty((0,4),dtype=np.float64)
    matrix=None;audit=dict(version=geometry.VERSION,image_id=row['image_id'],epoch=epoch,draw=draw,
        requested=False,applied=False,fallback=False,attempts=0,bbox_count=0,dropped_bbox_count=0)
    if row['partition']=='train' and ctx['config']['augmentation_profile']=='B':
        matrix,_,audit=geometry.choose_transform(empty,(h,w),seed=ctx['config']['seed'],epoch=epoch,draw=draw,
            image_id=row['image_id'],config=aug.aug_config(ctx['config']))
    if matrix is None:matrix=geometry.letterbox_matrix((h,w))
    canvas=geometry.warp_original(rgb,matrix)
    load_sample,_,_=attach_adapter(ctx['root']);pipeline=sys.modules[load_sample.__module__]
    canvas,brightness=pipeline.brightness(canvas,partition='train' if row['partition']=='train' else 'validation',
        profile='detector_s8' if row['partition']=='train' else 'identity',image_id=row['image_id'],
        seed=ctx['config']['seed'],epoch=epoch,draw=draw)
    image=np.ascontiguousarray(canvas.transpose(2,0,1),dtype=np.float32)/np.float32(255.)
    require(np.isfinite(image).all() and image.min()>=0 and image.max()<=1,'BACKGROUND_TENSOR')
    return dict(image=image,rgb=canvas,image_id=row['image_id'],group_id=row['group_id'],partition=row['partition'],
        target=dict(classes=np.empty(0,dtype=np.int64),source_boxes_xyxy=empty,boxes_xyxy=empty,
                    boxes_xywh_normalized=np.empty((0,4),dtype=np.float32)),
        affine=dict(source_shape=[h,w],input_shape=[640,640],method='source_to_canvas_affine',
                    source_to_canvas=matrix.tolist(),scalar_letterbox_inverse_valid=False),
        augmentation=brightness,geometry_audit=audit)

def sample_row(ctx,row,*,epoch=0,draw=0):
    require(row['partition']!='test','TEST_PAYLOAD_FORBIDDEN')
    if row['dataset']=='bdd_ai_background':return sample_background(ctx,row,epoch,draw)
    return aug.sample_row(ctx,row,epoch=epoch,draw=draw)

def fingerprint(ctx,pretrained,helper_path=None):
    fp=aug.fingerprint(ctx,pretrained)
    args=training_args(ctx,pretrained)
    fp.update(dataset_version=VERSION,master_sha256=ctx['contract']['master_sha256'],
        dataset_contract_sha256=binding.CONTRACT_SHA,dataset_zip_sha256=binding.ZIP_SHA,
        extension_sources=source_hashes(),helper_sha256=sha256(__file__),
        hyperparameters={k:v for k,v in args.items() if k not in ['data','model','project','name','device','exist_ok']},
        selected_counts={p:len(rr) for p,rr in ctx['rows'].items()},
        negative_holdout_ids_sha256=hashlib.sha256('\n'.join(r['image_id'] for r in ctx['background_holdout_rows']).encode()).hexdigest(),
        background_labels='AI_visual_review, not human confirmed',negative_train=435,negative_holdout=109,
        positive_supplement=208,excluded_known_positive_mislabels=1,
        purpose='new fine-tune from app best; old validation unchanged; held-out negatives development diagnostics',
        python_version=list(sys.version_info[:3]),ultralytics_commit=SOURCE_COMMIT)
    return fp

def source_hashes():
    return {**aug.source_hashes(),Path(__file__).name:sha256(__file__),'dataset_binding.py':sha256(binding.__file__)}

def evaluate_backgrounds(ctx,checkpoint,output,device='0',thresholds=(.25,.4,.5)):
    from ultralytics import YOLO
    from ultralytics.utils.ops import non_max_suppression
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    rows=ctx['background_holdout_rows'];require(len(rows)==109,'BACKGROUND_HOLDOUT_COUNTS')
    require(not {r['group_id'] for r in rows}&{r['group_id'] for r in ctx['rows']['train']},'BACKGROUND_GROUP_LEAK')
    require(Path(checkpoint).is_file(),'CHECKPOINT_MISSING')
    official=YOLO(str(checkpoint));require(official.task=='detect' and official.model.model[-1].nc==1,'PLATE_MODEL_REQUIRED')
    target=torch.device('cpu' if str(device)=='cpu' else 'cuda:'+str(device));model=official.model.to(target).float().eval()
    detailed=[]
    for row in rows:
        sample=sample_background(ctx,row);tensor=torch.from_numpy(sample['image']).unsqueeze(0).to(target)
        with torch.inference_mode():raw=model(tensor);det=non_max_suppression(raw,conf_thres=.001,iou_thres=.7,nc=1,max_det=300)[0]
        scores=det[:,4].detach().cpu().tolist() if len(det) else []
        detailed.append(dict(image_id=row['image_id'],group_id=row['group_id'],scores=scores,
            **{'fp_at_'+str(t):sum(v>=t for v in scores) for t in thresholds}))
    metrics={}
    for t in thresholds:
        values=[r['fp_at_'+str(t)] for r in detailed]
        metrics[str(t)]=dict(false_positive_boxes=sum(values),fp_per_image=sum(values)/len(rows),
            images_with_any_fp=sum(v>0 for v in values),image_fp_rate=sum(v>0 for v in values)/len(rows))
    result=dict(checkpoint_sha256=sha256(checkpoint),images=len(rows),thresholds=metrics,
        input=640,nms_iou=.7,amp=False,labels='AI negative crops',
        scope='development holdout after mining; not sealed final test; no precision/mAP claimed on all-negative set',
        test_evaluated=False)
    json_write(output/'background-metrics.json',result);json_write(output/'background-predictions.json',detailed)
    del official,model
    if target.type=='cuda':torch.cuda.empty_cache()
    return result
