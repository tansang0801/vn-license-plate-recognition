"""Complete the older AI-negative proposal audit without reading test pixels."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import screen_bdd_background_overlap as screen
from scripts.prepare_bdd_extra300 import OLD,sha,save

ART=Path(__file__).resolve().parents[1]/'artifacts/background-finetune-20261023-v001'
def main():
    ART.mkdir(exist_ok=True)
    out=ART/'old302-audit';out.mkdir(exist_ok=False)
    root=OLD/'ai-review-20261021-v001/ai-negative-candidates'
    old=json.loads((root/'manifest.json').read_text(encoding='utf-8'))['rows']
    sources={r['name']:r for r in json.loads((OLD/'selected.json').read_text(encoding='utf-8'))}
    selected=[]
    for r in old:
        s=sources[r['source_name']]
        for kind,path in [('source',Path(s['source_path'])),('crop',root/r['image'])]:
            selected.append({'review_image_id':r['candidate_id']+'_'+kind,'name':r['source_name'],
                'source_path':str(path),'source_sha256':sha(path)})
    save(out/'selected.json',selected)
    protected=[root/'manifest.json',OLD/'review/manifest.json',Path('D:/app/models/detection/best.pt')]
    save(out/'receipt.json',{'protected_before_after_sha256':{str(p):sha(p) for p in protected}})
    screen.OUT=out;screen.ART=out;screen.main()

if __name__=='__main__':main()
