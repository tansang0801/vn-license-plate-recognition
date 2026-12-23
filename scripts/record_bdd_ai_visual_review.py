"""Record explicit visual judgments after the assistant has seen each evidence sheet."""
import json
from datetime import datetime
from pathlib import Path

ROOT=Path('D:/TLCN/hard-cases/bdd100k-background-20261021-v001/ai-review-20261021-v001')
VERDICTS={'B':'background_clear','P':'plate_or_vehicle_risk','U':'uncertain'}


def record(page, notes):
    lines=[line.strip() for line in notes.strip().splitlines() if line.strip()]
    assert len(lines)==16
    path=ROOT/'visual-decisions.json'
    data=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    for offset,line in enumerate(lines):
        code,note=line.split('|',1)
        assert code in VERDICTS and note.strip()
        key=f'{(page-1)*16+offset+1:03d}'
        assert key not in data,'Never overwrite a visual judgment silently'
        data[key]={'crop_id':key,'verdict':VERDICTS[code],'note':note.strip(),
                   'evidence_sheet':f'sheets/crops-{page:02d}.jpg',
                   'reviewer':'Codex AI visual review','reviewed_at':datetime.now().astimezone().isoformat(),
                   'human_confirmed':False,'scope':'crop and surrounding context, not complete full-frame plate annotation'}
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Recorded page',page,'total judgments',len(data))
