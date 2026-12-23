"""Record only decisions actually made after viewing the evidence sheet."""
import sys,json
from datetime import datetime
from prepare_bdd_extra300 import OUT,save

def record(page,notes,root=OUT):
    proposals=json.loads((root/'proposals.json').read_text(encoding='utf-8'))[(page-1)*16:page*16]
    lines=[s.strip() for s in notes.strip().splitlines() if s.strip()]
    assert len(lines)==len(proposals),(len(lines),len(proposals))
    path=root/'visual-decisions.json'
    rows=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    for r,s in zip(proposals,lines):
        code,note=s.split('|',1);assert code in ['B','P','U'] and note.strip()
        assert r['crop_id'] not in rows
        rows[r['crop_id']]={'crop_id':r['crop_id'],'verdict':{'B':'background_clear','P':'plate_or_vehicle_risk','U':'uncertain'}[code],
            'note':note,'evidence_sheet':f'sheets/{page:02d}.jpg','reviewer':'Codex AI visual review',
            'reviewed_at':datetime.now().astimezone().isoformat(),'human_confirmed':False,'scope':'actual crop and surrounding context; not full-frame negative annotation'}
    save(path,rows)
    print('Recorded page',page,'total',len(rows))

if __name__=='__main__': record(int(sys.argv[1]),sys.stdin.read(),OUT/'round2' if len(sys.argv)>2 and sys.argv[2]=='round2' else OUT)
