"""Build isolated helper copies, leaving every historical notebook helper unchanged."""
from pathlib import Path
import ast,json,hashlib

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'notebooks/background_finetune'
def replace_functions(source,replacements,remove=()):
    lines=source.splitlines(keepends=True)
    nodes=[n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef)]
    for n in sorted(nodes,key=lambda n:n.lineno,reverse=True):
        if n.name in replacements:lines[n.lineno-1:n.end_lineno]=[replacements[n.name].rstrip()+'\n']
        elif n.name in remove:lines[n.lineno-1:n.end_lineno]=[]
    return ''.join(lines)
def main():
    OUT.mkdir(exist_ok=True)
    build=json.loads((ROOT/'artifacts/background-finetune-20261023-v001/dataset-build.json').read_text(encoding='utf-8'))
    contract=build['contract']
    (OUT/'dataset_binding.py').write_text('"""Frozen snapshot binding; changing input requires a new experiment."""\n'
        +'ZIP_SHA = '+repr(build['zip_sha256'])+'\nCHECKSUMS_SHA = '+repr(build['checksums_sha256'])
        +'\nCONTRACT_SHA = '+repr(build['contract_sha256'])+'\nCONTRACT = '+repr(contract)+'\n',encoding='utf-8')
    base=(ROOT/'notebooks/colab_plate_runtime.py').read_text(encoding='utf-8')
    original=ast.get_source_segment(base,next(n for n in ast.parse(base).body if isinstance(n,ast.FunctionDef) and n.name=='label_boxes'))
    original=original.replace("    payload_path(ctx['root'], row, 'label')",'''    if row.get('dataset')=='bdd_ai_background':
        from colab_background_finetune import background_path
        path=background_path(ctx,row,'label')
        require(sha256(path)==row['label_sha256']==hashlib.sha256(b'').hexdigest(),'BACKGROUND_LABEL_HASH')
        require(path.read_bytes()==b'','BACKGROUND_LABEL_NOT_EMPTY')
        return np.empty((0,4),dtype=np.float64)
    payload_path(ctx['root'], row, 'label')''')
    base=replace_functions(base,{'label_boxes':original});(OUT/'colab_plate_runtime.py').write_text(base,encoding='utf-8')
    aug=(ROOT/'notebooks/colab_plate_aug_runtime.py').read_text(encoding='utf-8')
    aug=aug.replace('    # Guard BEFORE stat/resolve/read on test payload, including diagnostic calls.', '''    if row.get('dataset')=='bdd_ai_background':
        from colab_background_finetune import sample_background
        return sample_background(ctx,row,epoch,draw)
    # Guard BEFORE stat/resolve/read on test payload, including diagnostic calls.''')
    (OUT/'colab_plate_aug_runtime.py').write_text(aug,encoding='utf-8')
    (OUT/'plate_geometry_augmentation.py').write_bytes((ROOT/'notebooks/plate_geometry_augmentation.py').read_bytes())
    maincode=(ROOT/'notebooks/colab_hardcase_finetune.py').read_text(encoding='utf-8')
    template=(ROOT/'scripts/background_finetune_operations.py').read_text(encoding='utf-8')
    replacements={n.name:ast.get_source_segment(template,n) for n in ast.parse(template).body if isinstance(n,ast.FunctionDef)}
    existing={n.name for n in ast.parse(maincode).body if isinstance(n,ast.FunctionDef)}
    maincode=replace_functions(maincode,{k:v for k,v in replacements.items() if k in existing},remove=['extract_supplement','validate_supplement'])
    maincode+='\n\n'+'\n\n'.join(v for k,v in replacements.items() if k not in existing)+'\n'
    maincode=maincode.replace('import colab_plate_runtime as base','import dataset_binding as binding\nimport colab_plate_runtime as base')
    maincode=maincode.replace("VERSION = 'hardcase-finetune/2'","VERSION = 'background-finetune/1'")
    maincode=maincode.replace("self._aug_counts.update(old_seen=0,supplement_seen=0)","self._aug_counts.update(old_seen=0,supplement_seen=0,background_seen=0)")
    maincode=maincode.replace("key='supplement_seen' if a['image_id'].startswith('hc20261016v2_') else 'old_seen'", "key='background_seen' if a['image_id'].startswith('bdd_') else 'supplement_seen' if a['image_id'].startswith('hc20261016v2_') else 'old_seen'")
    maincode=maincode.replace("rows=dict(train=ctx['rows']['train'][:2]+[ctx['supplement_rows'][0],ctx['supplement_rows'][74]],validation=ctx['rows']['validation'][:2])", "rows=dict(train=ctx['rows']['train'][:2]+[ctx['supplement_rows'][0],ctx['supplement_rows'][74]]+ctx['background_train_rows'][:2],validation=ctx['rows']['validation'][:2])")
    maincode=maincode.replace('train_images=4','train_images=6').replace('train_images_per_epoch=4','train_images_per_epoch=6')
    maincode=maincode.replace("checkpoint['global_step']==2","checkpoint['global_step']==3").replace('global_step=tr.global_step==2','global_step=tr.global_step==3')
    maincode=maincode.replace('resumed.global_step==4','resumed.global_step==6').replace('optimizer_updates=4','optimizer_updates=6')
    maincode=maincode.replace('Four real train images (2 parent +2 additions)', 'Six real train images (2 parent +2 positives +2 backgrounds)')
    (OUT/'colab_background_finetune.py').write_text(maincode,encoding='utf-8')
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.glob('*.py')}
    for p in OUT.glob('*.py'):ast.parse(p.read_text(encoding='utf-8'))
    print(json.dumps(hashes,indent=2))

if __name__=='__main__':main()
