"""Reuse hash-bound reference screening for new full sources and actual crops."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.prepare_bdd_extra300 import OUT,ART,sha,save
from scripts import screen_bdd_background_overlap as screen

def main():
    global OUT,ART
    if len(sys.argv)>1 and sys.argv[1]=='round2':
        OUT=OUT/'round2';ART=ART/'round2';ART.mkdir(exist_ok=False)
    proposals=json.loads((OUT/'proposals.json').read_text(encoding='utf-8'))
    decisions=json.loads((OUT/'visual-decisions.json').read_text(encoding='utf-8'))
    audit=OUT/'overlap-audit'; audit.mkdir(exist_ok=False)
    art=ART/'overlap-audit';art.mkdir(exist_ok=False)
    selected=[]
    for r in proposals:
        if decisions[r['crop_id']]['verdict']!='background_clear':continue
        for kind,path in [('source',Path(r['source_path'])),('crop',OUT/'crops'/f"{r['crop_id']}.png")]:
            selected.append({'review_image_id':f"{r['crop_id']}_{kind}",'name':r['source_name'],
                'source_path':str(path),'source_sha256':sha(path)})
    protected_path=OUT/'protected-before.json'
    if not protected_path.exists():protected_path=OUT.parent/'protected-before.json'
    protected=json.loads(protected_path.read_text(encoding='utf-8'))
    save(audit/'selected.json',selected)
    save(audit/'receipt.json',{'protected_before_after_sha256':protected})
    screen.OUT=audit;screen.ART=art
    screen.main()

if __name__=='__main__':main()
