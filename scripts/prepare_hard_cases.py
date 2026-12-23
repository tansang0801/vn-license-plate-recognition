"""Seed a separate review corpus from app-used RGB photos; never approve predictions."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from PIL import Image, ImageOps
from scripts.hard_case_review import HardCaseStore, DEFAULT_ROOT, atomic, digest

ROOT=Path(__file__).resolve().parents[1]
APP=Path('D:/app')

def pixel_hash(data):
    with Image.open(io.BytesIO(data)) as im:
        im=ImageOps.exif_transpose(im).convert('RGB'); w,h=im.size
        return digest(f'{w}x{h}:'.encode()+im.tobytes())

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--root',type=Path,default=DEFAULT_ROOT); args=parser.parse_args()
    if (args.root/'manifest.json').exists():
        raise ValueError('Bộ ảnh đã tồn tại. Dùng Thêm ảnh trong app để giữ tiến độ; không chạy lại importer.')
    store=HardCaseStore(args.root)
    known_ai=ROOT/'artifacts/synthetic-detection-challenge-20261013-side-v001/hard-street.png'
    ai_pixels={pixel_hash(known_ai.read_bytes())} if known_ai.is_file() else set()
    skipped=[]; source_hashes={}; runs=sorted((APP/'outputs').glob('2026*/results.json'))
    for report in runs:
        batch=json.loads(report.read_text(encoding='utf-8'))
        if batch.get('parameters',{}).get('mode') not in {'detection','pipeline'}: continue
        for result in batch.get('results',[]):
            rel=result.get('original_file')
            if not rel: continue
            source=(report.parent/rel).resolve()
            if not source.is_relative_to(report.parent.resolve()) or not source.is_file(): continue
            data=source.read_bytes(); pixels=pixel_hash(data); name=result.get('image_name',source.name)
            if pixels in ai_pixels or any(v in name.lower() for v in ('synthetic','chatgpt','hard-street')):
                skipped.append({'run':batch.get('run_id'),'name':name,'reason':'known_or_named_AI_diagnostic'}); continue
            source_hashes[str(source)]=digest(data)
            row=store.import_bytes(name,data,{'origin':'existing_app_run','run_id':batch.get('run_id'),
                                   'source_path':str(source),'original_upload_sha256':result.get('image_sha256'),
                                   'usage':'Previously used for debugging; not independent final test.'})
            entry=store.row(row['image_id'])
            suggestions={'run_id':batch.get('run_id'),'profile':batch.get('parameters',{}).get('detection_profile','standard640'),
                         'boxes':[{'box':p.get('box_clipped_xyxy') or p['box_xyxy'],'confidence':p['detection_conf']}
                                  for p in result.get('plates',[]) if p.get('box_xyxy') and p.get('detection_conf') is not None]}
            # One most recent observation per profile; never used as annotation.
            entry['suggestions']=[s for s in entry['suggestions'] if s['profile']!=suggestions['profile']]+[suggestions]
            store.save_manifest()
    for source,expected in source_hashes.items(): assert digest(Path(source).read_bytes())==expected
    receipt={'corpus':str(store.root),'image_count':len(store.rows),'approved_count':0,
             'skipped_AI_observations':skipped,'source_hashes_unchanged':source_hashes,
             'source_kind':'needs_user_verification','labels_promoted':False,'training':False,
             'warning':'Ảnh đã dùng debug không phải final test. Chưa kiểm membership/trùng với dataset cũ; chưa đủ để train.'}
    atomic(store.root/'import-receipt.json',receipt)
    (store.root/'start_review.cmd').write_text('@echo off\r\npowershell.exe -NoProfile -ExecutionPolicy Bypass -File "D:\\ChatGPT\\TLCN-KLTN\\scripts\\start_hard_case_review.ps1"\r\n',encoding='ascii')
    print(json.dumps({'corpus':str(store.root),'images':len(store.rows),'AI_observations_skipped':len(skipped),'approved':len(store.decisions)},ensure_ascii=False))

if __name__=='__main__': main()
