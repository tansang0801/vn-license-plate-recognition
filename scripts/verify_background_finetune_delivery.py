"""Verify the authored notebook and every ZIP payload without executing training."""
from pathlib import Path
import ast,csv,hashlib,json,zipfile
from collections import Counter
import nbformat

ROOT=Path(__file__).resolve().parents[1];ART=ROOT/'artifacts/background-finetune-20261023-v001'
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def main():
    build=json.loads((ART/'dataset-build.json').read_text());root=Path(build['dataset_root']);archive=Path(build['zip'])
    checks=[]
    def check(name,ok):assert ok,name;checks.append({'name':name,'passed':True})
    check('archive_sha256_matches_sidecar',sha(archive)==build['zip_sha256']==archive.with_suffix('.zip.sha256').read_text().split()[0])
    expected=json.loads((root/'checksums.json').read_text())
    check('frozen_contract_and_checksums_bindings',sha(root/'dataset-contract.json')==build['contract_sha256'] and sha(root/'checksums.json')==build['checksums_sha256'])
    with zipfile.ZipFile(archive) as z:
        names=z.namelist();check('zip_exact_allowlist_and_no_duplicate_entries',len(names)==len(set(names)) and set(names)==set(expected)|{'checksums.json'})
        check('no_test_pixels_or_labels_in_zip',not any('/test/' in n for n in names))
        for i,n in enumerate(names,1):
            h=hashlib.sha256()
            with z.open(n) as f:
                for b in iter(lambda:f.read(1048576),b''):h.update(b)
            if n=='checksums.json':assert h.hexdigest()==build['checksums_sha256']
            else:assert h.hexdigest()==expected[n],n
            if i%15000==0:print('ZIP CRC/SHA entries checked:',i,flush=True)
    check('all_zip_payloads_crc_and_sha256_verified',True)
    with (root/'master_split.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    check('counts_match_frozen_contract',dict(Counter(r['partition'] for r in rows))==build['contract']['counts'])
    train=[r for r in rows if r['partition']=='train'];hold=[r for r in rows if r['partition']=='background_holdout']
    check('background_435_train_109_holdout_and_no_group_leak',sum(r['dataset']=='bdd_ai_background' for r in train)==435 and len(hold)==109 and not {r['group_id'] for r in train}&{r['group_id'] for r in hold})
    for r in rows:
        if r['partition']=='test':continue
        for key in ['image','label']:assert expected[r[key]]==r[key+'_sha256']
        if r['dataset']=='bdd_ai_background':assert (root/r['label']).read_bytes()==b''
    check('row_hashes_and_negative_empty_labels',True)
    nbpath=ROOT/'notebooks/train_yolo11n_background_finetune.ipynb';nb=nbformat.read(nbpath,4);nbformat.validate(nb)
    check('notebook_nbformat_clean_outputs',all(not c.outputs and c.execution_count is None for c in nb.cells if c.cell_type=='code'))
    for c in nb.cells:
        if c.cell_type=='code':ast.parse(c.source)
    check('every_code_cell_python_syntax',True)
    emb=next(c.source for c in nb.cells if c.cell_type=='code' and 'HELPER_SOURCES = ' in c.source)
    nodes=ast.parse(emb).body
    sources=ast.literal_eval(next(n.value for n in nodes if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='HELPER_SOURCES' for t in n.targets)))
    hashes=ast.literal_eval(next(n.value for n in nodes if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='HELPER_HASHES' for t in n.targets)))
    for name,s in sources.items():
        ast.parse(s);assert s==(ROOT/'notebooks/background_finetune'/name).read_text(encoding='utf-8')
        assert hashlib.sha256(s.encode()).hexdigest()==hashes[name]
    check('all_five_embedded_helpers_match_disk_and_sha',len(sources)==5)
    allcode='\n'.join(c.source for c in nb.cells if c.cell_type=='code' and 'HELPER_SOURCES = ' not in c.source)
    check('train_eval_probe_off_by_default',all(x in allcode for x in ['RUN_TRAINING=False','RUN_EVALUATION=False','RUN_RESUME_PROBE=False','RESUME_PATH=None']))
    check('smoke_evidence_defined_before_train_gate','SMOKE_EVIDENCE=dict(device=str(device)' in allcode and "globals().get('SMOKE_EVIDENCE'" in allcode)
    smoke=next(c.source for c in nb.cells if c.cell_type=='code' and 'SMOKE_REPORT=[]' in c.source)
    check('smoke_initializes_training_namespace_before_loss',
          'from ultralytics.cfg import get_cfg' in smoke and
          smoke.index('model.args=get_cfg(overrides=pr.training_args(CTX,PRETRAINED))') <
          smoke.index('model.criterion=None') < smoke.index('loss,items=model(batch)'))
    check('evaluation_compares_initial_new_and_background',all(x in allcode for x in ['validation-comparison.json','background-comparison.json','fp_per_image_at025',"('initial',PRETRAINED)"]))
    check('evaluation_uses_canonical_nms_for_frozen_helper',
          'from ultralytics.utils.nms import non_max_suppression' in allcode and
          'ultra_ops.non_max_suppression=non_max_suppression' in allcode)
    check('only_new_dataset_no_source_zip_renapping','detection_supplement_209' not in allcode and 'SUPPLEMENT_ZIP_PATH' not in allcode and 'vnlp_bdd_background_20261023_v001_colab.zip' in allcode)
    check('model_initialization_unchanged',sha('D:/app/models/detection/best.pt')==build['contract']['initial_sha256'])
    oldnb=nbformat.read(ROOT/'notebooks/train_yolo11n_hardcases_finetune.ipynb',4)
    oldemb=next(c.source for c in oldnb.cells if c.cell_type=='code' and 'HELPER_HASHES = ' in c.source)
    oldnodes=ast.parse(oldemb).body
    oldhash=ast.literal_eval(next(n.value for n in oldnodes if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='HELPER_HASHES' for t in n.targets)))
    check('all_historical_notebook_helpers_unchanged',all(sha(ROOT/'notebooks'/n)==h for n,h in oldhash.items()))
    check('top_level_notebook_delivery_identical',sha(nbpath)==sha('D:/TLCN/notebook/train_yolo11n_background_finetune.ipynb'))
    result=dict(passed=len(checks),failed=0,checks=checks,zip_members=len(names),zip_bytes=archive.stat().st_size,
        zip_sha256=build['zip_sha256'],notebook_sha256=sha(nbpath),local_training_optimizer_updates=0,
        colab_setup_gpu_training_validation_not_executed=True)
    (ART/'delivery-verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2))

if __name__=='__main__':main()
