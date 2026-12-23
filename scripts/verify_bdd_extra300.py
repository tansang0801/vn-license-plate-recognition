"""Independent read-only delivery verification; write only verification artifacts."""
import json,hashlib,re,zipfile,sys,subprocess
from pathlib import Path
from collections import Counter
from PIL import Image,ImageOps
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.prepare_bdd_extra300 import OUT,ART,OLD,sha,save
from scripts.finalize_bdd_extra300 import feature

def pixel(im):return hashlib.sha256(f'{im.width}x{im.height}:'.encode()+im.tobytes()).hexdigest()
def main():
    checks=[]
    def check(name,ok):
        assert ok,name
        checks.append({'name':name,'passed':True})
    package=OUT/'ai-background-300';manifest=json.loads((package/'manifest.json').read_text(encoding='utf-8'));rows=manifest['rows']
    gallery=json.loads((OUT/'reviewed-proposals.json').read_text(encoding='utf-8'))
    receipt=json.loads((OUT/'receipt.json').read_text(encoding='utf-8'))
    check('exactly_300_images_labels_and_rows',len(rows)==len(list((package/'images').glob('*.png')))==len(list((package/'labels').glob('*.txt')))==300)
    check('all_568_decisions_present',len(gallery)==568 and len({r['crop_id'] for r in gallery})==568)
    chosen={r['crop_id']:r for r in gallery if r['selected']}
    check('selected_only_clear_and_no_exclusion_flags',len(chosen)==300 and all(r['visual_verdict']=='background_clear' and not r['exclusion_reasons'] for r in chosen.values()))
    check('manifest_matches_gallery',set(chosen)=={r['crop_id'] for r in rows})
    check('AI_provenance_unassigned_split_no_train',manifest['annotation_origin']=='AI_visual_review' and not manifest['human_confirmed'] and not manifest['training_ready'] and manifest['split']=='unassigned' and not (package/'data.yaml').exists())
    old=json.loads((OLD/'ai-review-20261021-v001/ai-negative-candidates/manifest.json').read_text(encoding='utf-8'))['rows']
    oldpixels={r['pixel_sha256'] for r in old};pixels=set();sourcegroups=set();newfeatures=[];oldfeatures=[]
    oldroot=OLD/'ai-review-20261021-v001/ai-negative-candidates'
    for r in old:
        with Image.open(oldroot/r['image']) as im:oldfeatures.append(feature(im.convert('RGB')))
    for r in rows:
        path=package/r['image'];label=package/r['label']
        assert sha(path)==r['image_sha256'] and sha(label)==r['label_sha256'] and label.read_bytes()==b''
        assert sha(r['source_path'])==r['source_sha256']
        with Image.open(r['source_path']) as raw:expected=ImageOps.exif_transpose(raw).convert('RGB').crop(r['crop_xyxy'])
        with Image.open(path) as raw:rgb=raw.convert('RGB')
        assert rgb.size==(r['width'],r['height'])==expected.size and rgb.tobytes()==expected.tobytes()
        key=pixel(rgb);assert key==r['pixel_sha256'] and key not in pixels and key not in oldpixels
        pixels.add(key);sourcegroups.add(r['source_group'])
        f=feature(rgb)
        assert all((f^o).bit_count()>4 for o in oldfeatures+newfeatures)
        newfeatures.append(f)
        assert r['annotation_origin']=='AI_visual_review' and not r['human_confirmed'] and not r['training_ready']
    check('all_300_native_pixel_replay_hashes_and_empty_labels',True)
    check('zero_duplicate_pixels_new_and_prior302',len(pixels)==300)
    check('actual_crop_phash_vs_prior302_and_internal_gt4',len(newfeatures)==300)
    oldgroups={'bdd_'+Path(r['name']).stem.split('-')[0] for r in json.loads((OLD/'selected.json').read_text(encoding='utf-8'))}
    check('300_distinct_source_groups_excluding_previous500',len(sourcegroups)==300 and not sourcegroups&oldgroups)
    previous=json.loads((OLD/'selected.json').read_text(encoding='utf-8'))
    check('source_bytes_and_RGB_disjoint_from_prior500',len({r['source_pixel_sha256'] for r in rows})==300 and not {r['source_pixel_sha256'] for r in rows}&{r['pixel_sha256'] for r in previous} and not {r['source_sha256'] for r in rows}&{r['source_sha256'] for r in previous})
    for root in [OUT,OUT/'round2']:
        aa={r['image_id']:r for r in json.loads((root/'overlap-audit/overlap-screen.json').read_text(encoding='utf-8'))}
        for cid in chosen:
            if cid+'_source' not in aa:continue
            for kind in ['source','crop']:
                a=aa[cid+'_'+kind];assert not a['exact_source_byte_matches'] and not a['exact_RGB_matches_train_validation'] and not a['phash_review_candidates']
    check('chosen_source_and_crop_old_dataset_screens_clear',True)
    expected_checks=json.loads((package/'checksums.json').read_text(encoding='utf-8'))
    check('602_manifest_readme_and_600_data_checksum_entries',len(expected_checks)==602 and all(sha(package/p)==h for p,h in expected_checks.items()))
    archive=Path(receipt['package']);check('zip_sha256_and_sidecar_match',sha(archive)==receipt['package_sha256']==archive.with_suffix('.zip.sha256').read_text().split()[0])
    with zipfile.ZipFile(archive) as z:
        assert len(z.namelist())==603 and z.testzip() is None
        assert all(hashlib.sha256(z.read(name)).hexdigest()==sha(package/name) for name in z.namelist())
    check('zip_crc_and_all603_members_match_disk',True)
    protected=json.loads((OUT/'protected-before.json').read_text(encoding='utf-8'))
    check('original_model_and_review_files_unchanged',all(sha(p)==h for p,h in protected.items()))
    page=(OUT/'KET-QUA-300-ANH.html').read_text(encoding='utf-8')
    embedded=json.loads(re.search(r'<script id="data" type="application/json">(.*?)</script>',page,re.S).group(1))
    check('gallery_embedded_records_match',embedded==gallery)
    for r in gallery:
        for k in ['crop_url','context_url','evidence_sheet']:assert (OUT/r[k]).is_file()
        assert Path(r['source_path']).is_file()
    check('all_crop_context_sheet_source_links_exist',True)
    js=re.findall(r'<script>(.*?)</script>',page,re.S)[0];jsfile=ART/'gallery.js';jsfile.write_text(js,encoding='utf-8')
    run=subprocess.run(['C:/Program Files/nodejs/node.exe','--check',str(jsfile)],capture_output=True,text=True)
    check('gallery_javascript_syntax',run.returncode==0)
    # Run the actual rendering/filter code with a tiny DOM double; not a graphical browser test.
    harness='''const fs=require('fs'),vm=require('vm');const nodes={};function node(){return {value:'',textContent:'',children:[],append(...items){this.children.push(...items)},replaceChildren(){this.children=[]},addEventListener(){}}};for(const id of ['data','filter','query','cards','count'])nodes[id]=node();nodes.data.textContent=fs.readFileSync(process.argv[2],'utf8');nodes.filter.value='selected';const context={document:{getElementById(id){return nodes[id]},createElement(){return node()},createTextNode(s){return s}},console};vm.createContext(context);vm.runInContext(fs.readFileSync(process.argv[3],'utf8'),context);const expected={selected:300,clear:412,uncertain:128,risk:28,excluded:268,all:568};for(const [mode,count]of Object.entries(expected)){nodes.filter.value=mode;vm.runInContext('draw()',context);if(nodes.cards.children.length!==count)throw Error(mode+': '+nodes.cards.children.length)}console.log('All six gallery filters PASS');'''
    harnessfile=ART/'verify-gallery.cjs';harnessfile.write_text(harness,encoding='utf-8')
    run=subprocess.run(['C:/Program Files/nodejs/node.exe',str(harnessfile),str(OUT/'reviewed-proposals.json'),str(jsfile)],capture_output=True,text=True)
    check('gallery_actual_render_and_six_filters_dom_double',run.returncode==0)
    result={'passed':len(checks),'failed':0,'checks':checks,'native_crops_replayed':300,'graphical_browser_test':False,'package_bytes':archive.stat().st_size,'package_sha256':sha(archive)}
    save(ART/'verification.json',result);save(OUT/'verification.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
