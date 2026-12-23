"""Verify and record delivery without changing labels or running models."""
from pathlib import Path
from datetime import datetime
import ast, hashlib, json, re, urllib.request
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
CORPUS=Path('D:/TLCN/hard-cases/20261014-v001')
OUT=ROOT/'artifacts/hard-case-review-20261014-v001'
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
receipt=json.loads((CORPUS/'import-receipt.json').read_text(encoding='utf-8'))
for path,expected in receipt['source_hashes_unchanged'].items(): assert sha(Path(path))==expected
state=json.loads(urllib.request.urlopen('http://127.0.0.1:8766/api/state',timeout=10).read())
assert state['root']==str(CORPUS)
assert len(state['rows'])==23 and not state['decisions']
assert not list((CORPUS/'exports').iterdir())
for row in state['rows']: assert sha(CORPUS/row['relative_path'])==row['image_sha256']
tests=list(ET.parse(ROOT/'artifacts/hard-case-tool-tests-20261014-release.xml').getroot().iter('testsuite'))
assert sum(int(s.attrib['tests']) for s in tests)==26
assert all(int(s.attrib['errors'])+int(s.attrib['failures'])==0 for s in tests)
paths=['scripts/hard_case_review.py','scripts/hard_case_review_ui.html','scripts/prepare_hard_cases.py',
       'scripts/start_hard_case_review.ps1','start_hard_case_review.cmd',
       'tests/test_hard_case_review.py','tests/test_hard_case_review_http.py']
for path in paths:
    if path.endswith('.py'): ast.parse((ROOT/path).read_text(encoding='utf-8'))
script=re.search(r'<script>(.*?)</script>',(ROOT/'scripts/hard_case_review_ui.html').read_text(encoding='utf-8'),re.S).group(1)
(OUT/'ui-script.js').write_text(script,encoding='utf-8')
model_hashes={name:sha(Path('D:/app/models')/name/'best.pt') for name in ('detection','ocr')}
assert model_hashes=={'detection':'0ddd9fb2d951204ba73bc02fea7c754c7815e82a2db6c89dc93b42c295f5acc3',
                      'ocr':'e17b251683af3cd853e15b5f2542a95e94936d79030812152348095307ac068a'}
fixture=json.loads((OUT/'ui-fixtures/corpus/manifest.json').read_text(encoding='utf-8'))
assert len(fixture['rows'])==2
assert len(fixture['rows'][0]['provenance'])>=2
verification={'at':datetime.now().astimezone().isoformat(),'corpus':str(CORPUS),'image_count':23,
              'approved_count':0,'test_count_passed':26,'model_hashes_unchanged':model_hashes,
              'source_images_hashes_unchanged':True,'syntax_python':'PASS','syntax_js':'node --check; see command output',
              'health':'PASS','launcher':'PASS after UTF8-BOM repair','browser_fixture':{
                  'draw':'PASS','zoom150_source_coordinates':'PASS: [50,50,150,100]',
                  'move':'PASS: delta30,10 source pixels','resize':'PASS','delete':'PASS','save_reload':'PASS',
                  'crop_new_pending':'PASS','upload_duplicate':'PASS','draft_export_gate':'PASS'},
              'photo_labels_approved_by_agent':False,'old_dataset_modified':False,'model_forward_calls':0,
              'train':False,'packages_installed':False,'old_split_overlap_audited':False,
              'training_ready':False,'next_action':'Human review labels and groups; overlap audit and merged derivative before fine-tune.',
              'source_hashes':{p:sha(ROOT/p) for p in paths},'screenshot':str(OUT/'review-app.png')}
(OUT/'verification.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
(OUT/'import-receipt.json').write_bytes((CORPUS/'import-receipt.json').read_bytes())
guide=ROOT/'docs/huong-dan-duyet-anh-kho-2026-10-14.md'
(CORPUS/'README.md').write_bytes(guide.read_bytes())
entry=f"\n## {verification['at']} — HARD-CASE-REVIEW-IMPLEMENTATION-20261014-001\n\nĐã dựng app gán nhãn local8766 vàcorpus{CORPUS}:23ảnh dedupdecodedpixels từ app, bỏ12quan sát AIđãbiết; tất cảpending/chưaảnhnàoagentphêduyệt. Cócanvasvẽ/move/resize/zoom/crop, predictioncamthamkhảo táchprofile, upload, draft/revision/audit, gatehuman/scene/source, YOLOexportnegative/UUID/SHA.26testPASS; Chromefixturedraw150%/delete/move/resize/save-reload/crop-pending/uploaddup/exportgatePASS; AST/JS/launcher/healthPASS. LỗiUTF8PowerShellđãsửaBOMvàretryPASS.0forward/0train/0cài/tải; checkpoint vànguồnảnhappgiữhash, khôngsửaold dataset/split. Chưaoverlapaudit/nhãnhuman/mergedderivative; training_readyfalse. Hồ sơ {OUT}; hướngdẫn {guide}.\n"
for journal in (ROOT/'docs/nhat-ky-thuc-nghiem-colab.md',Path('D:/app/docs/nhat-ky-chay-app.md')):
    if 'HARD-CASE-REVIEW-IMPLEMENTATION-20261014-001' not in journal.read_text(encoding='utf-8'):
        with journal.open('a',encoding='utf-8') as stream: stream.write(entry)
print(json.dumps({'images':23,'approved':0,'tests':26,'training_ready':False,'guide':str(guide)},ensure_ascii=False))
