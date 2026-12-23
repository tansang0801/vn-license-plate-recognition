"""Use the existing review UI for the new VNLP + OCR semantic queue.

AI observations are stored separately, never as human signoff or label promotion.
Only exported train/validation images are reachable through this app.
"""
import argparse
import csv
import io
import json
from http.server import ThreadingHTTPServer
from pathlib import Path

from PIL import Image, ImageDraw

from scripts.vnlp_s3_review_app import ReviewStore, csv_rows, file_hash, handler_for
from scripts.plate_input_pipeline import read_verified

ROOT = Path(__file__).resolve().parents[1]
DELIVERY = ROOT / 'artifacts/dataset-processing-20261005-v001'
ENHANCEMENTS = ROOT / 'artifacts/ocr-enhancement-review-20261006-v001'


class ProcessingReviewStore(ReviewStore):
    def __init__(self, work, enhancement_root=ENHANCEMENTS):
        self.package = DELIVERY
        self.work = Path(work).resolve()
        self.queue_hash = file_hash(DELIVERY / 'semantic-review-queue.csv')
        contract = json.loads((DELIVERY / 'execution-contract.json').read_text(encoding='utf-8'))
        self.datasets = {}
        self.resolved_bindings = {}
        self.excluded_ids = set()
        for task, key, name in [('VNLP', 'detection', 'master_split.csv'), ('OCR', 'ocr', 'manifest.csv')]:
            spec = contract['datasets'][key]
            original_root = Path(spec['root'])
            dataset_root = original_root
            if not original_root.is_dir():
                # A directory rename is accepted only if all metadata hashes
                # bind uniquely to the original execution contract.
                matches = [p for p in original_root.parent.iterdir() if p.is_dir() and
                           all((p / n).is_file() and file_hash(p / n) == r['sha256'] for n, r in spec['files'].items())]
                if len(matches) != 1:
                    raise ValueError('Missing dataset: no unique hash-identical renamed directory')
                dataset_root = matches[0]
            for n, ref in spec['files'].items():
                if file_hash(dataset_root / n) != ref['sha256']:
                    raise ValueError('Dataset metadata hash changed')
            self.datasets[task] = (dataset_root, {r['image_id']: r for r in csv_rows(dataset_root / name)})
            if task == 'OCR' and (dataset_root / 'review_exclusions.json').is_file():
                receipt = json.loads((dataset_root / 'review_exclusions.json').read_text(encoding='utf-8'))
                hashes = json.loads((dataset_root / 'checksums.json').read_text(encoding='utf-8'))
                if file_hash(dataset_root / 'review_exclusions.json') != hashes['review_exclusions.json']:
                    raise ValueError('Review exclusion receipt changed')
                self.excluded_ids = set(receipt['excluded_image_ids'])
                if self.excluded_ids & set(self.datasets[task][1]):
                    raise ValueError('Excluded image remains in active manifest')
            if task == 'VNLP':
                hashes = json.loads((dataset_root / 'checksums.json').read_text(encoding='utf-8'))
                if file_hash(dataset_root / 'normalized_metadata.csv') != hashes['normalized_metadata.csv']:
                    raise ValueError('Detector metadata hash changed')
                metadata = {r['image_id']: r for r in csv_rows(dataset_root / 'normalized_metadata.csv')}
                self.datasets[task] = (dataset_root, {iid: dict(metadata[iid], **r) for iid, r in self.datasets[task][1].items()})
            self.resolved_bindings[task] = dict(contract_root=str(original_root), current_root=str(dataset_root), metadata_hashes_verified=True)
        self.rows = []
        self.sources = {}
        for q in csv_rows(DELIVERY / 'semantic-review-queue.csv'):
            task = q['dataset']
            if task == 'OCR' and q['image_id'] in self.excluded_ids:
                continue
            root, manifest = self.datasets[task]
            row = manifest[q['image_id']]
            part = row['partition'] if task == 'VNLP' else row['split']
            if part not in {'train', 'validation'} or part != q['partition'] or row['group_id'] != q['group_id'] or row['image_sha256'] != q['source_sha256']:
                raise ValueError('Queue membership/source binding mismatch; test disabled')
            if task == 'OCR' and (row['status'] != 'exported' or row['source_kind'] == 'generated' and part != 'train' or row['text'] != q['current_label']):
                raise ValueError('OCR target/exclusion mismatch')
            if task == 'VNLP' and row['approved_bbox_xyxy'] != q['current_label']:
                raise ValueError('Detector target mismatch')
            self.sources[q['image_id']] = (root, row, q)
            reason = q['reason'].replace(';', '|')
            priority = '1' if task == 'VNLP' or 'source_whole_string_unresolved' in reason else ('2' if 'rare_J' in reason else '3')
            self.rows.append(dict(image_id=q['image_id'], relative_path=f"{task}/{q['source_relative_path']}",
                source_sha256=q['source_sha256'], priority=priority, reason_codes=reason, evidence_refs=str(DELIVERY / 'semantic-review-queue.csv'),
                exact_group='', exact_peer_paths='', exact_conflict_kind=f"{part} · {q['raw_label']}", near_groups='',
                raw_plate=q['current_label'] if task == 'OCR' else q['raw_label'],
                raw_bbox_xyxy=q['current_label'] if task == 'VNLP' else f"0,0,{row['width']},{row['height']}",
                review_status='pending_AI_check', needs_second_reviewer='no', image='', overlay='', crop='',
                dataset=task, partition=part, width=row['width'], height=row['height']))
        self.by_id = {r['image_id']: r for r in self.rows}
        if len(self.by_id) != len(self.rows):
            raise ValueError('Duplicate IDs')
        self.by_path = {r['relative_path']: r for r in self.rows}
        self.enhancements = {}
        self.enhancement_root = Path(enhancement_root) if enhancement_root is not None else None
        if self.enhancement_root is not None and self.enhancement_root.is_dir():
            self.load_enhancements()
        self.work.mkdir(parents=True, exist_ok=True)
        (self.work / 'resolved_bindings.json').write_text(json.dumps(self.resolved_bindings, ensure_ascii=False, indent=2), encoding='utf-8')
        self.drafts_path = self.work / 'review_progress.json'
        self.export_path = self.work / 'review_decisions.csv'
        if self.drafts_path.exists():
            state = json.loads(self.drafts_path.read_text(encoding='utf-8'))
            if state['queue_sha256'] != self.queue_hash or state['package'] != self.package.name:
                raise ValueError('Saved progress belongs to another queue')
            self.decisions = {iid: d for iid, d in state['decisions'].items() if iid not in self.excluded_ids}
        else:
            self.decisions = {}

    def load_enhancements(self):
        path = self.enhancement_root
        validation = json.loads((path / 'validation.json').read_text(encoding='utf-8'))
        if (validation['schema'] != 'ocr-enhancement-review/1'
                or validation['source_queue_sha256'] != self.queue_hash
                or file_hash(path / 'manifest.csv') != validation['manifest_sha256']):
            raise ValueError('Enhancement package binding/hash mismatch')
        records = csv_rows(path / 'manifest.csv')
        for preview in records:
            iid = preview['image_id']
            if iid in self.excluded_ids:
                continue
            if iid not in self.sources or iid in self.enhancements:
                raise ValueError('Enhancement image absent from queue or duplicate')
            _, source, q = self.sources[iid]
            if (q['dataset'] != 'OCR' or source['source_kind'] != 'cropped'
                    or preview['source_sha256'] != source['image_sha256']
                    or preview['current_label'] != source['text']
                    or preview['partition'] != source['split']
                    or preview['group_id'] != source['group_id']
                    or preview['source_width'] != source['width']
                    or preview['source_height'] != source['height']
                    or preview['status'] != 'preview_only_unresolved'
                    or preview['human_verified'].lower() != 'false'
                    or int(preview['output_width']) != 4 * int(source['width'])
                    or int(preview['output_height']) != 4 * int(source['height'])):
                raise ValueError('Enhancement source/label/split/dimension mismatch')
            self.enhancements[iid] = preview
            self.by_id[iid]['reason_codes'] += '|enhancement_preview'
            self.by_id[iid]['enhancement_available'] = True
        if len(records) != validation['input_count']:
            raise ValueError('Enhancement count mismatch')

    def media(self, iid, kind):
        if iid not in self.sources or kind not in {'image', 'overlay', 'crop', 'resize', 'contrast', 'sharp'}:
            raise KeyError('Not in active train/validation queue')
        root, row, q = self.sources[iid]
        rel = row['image'] if q['dataset'] == 'VNLP' else row['export_relative_path']
        raw = read_verified(root, rel, row['image_sha256'])
        im = Image.open(io.BytesIO(raw)).convert('RGB')
        if im.size != (int(row['width']), int(row['height'])):
            raise ValueError('Image frame changed')
        if kind in {'resize', 'contrast', 'sharp'}:
            if iid not in self.enhancements:
                raise KeyError('No processed preview for this image')
            preview = self.enhancements[iid]
            data = read_verified(self.enhancement_root, preview[kind], preview[kind + '_sha256'])
            with Image.open(io.BytesIO(data)) as processed:
                if processed.format != 'PNG' or processed.size != (int(preview['output_width']), int(preview['output_height'])):
                    raise ValueError('Enhancement output frame changed')
            return data
        if q['dataset'] == 'VNLP':
            box = tuple(map(int, row['approved_bbox_xyxy'].split(',')))
            if kind == 'crop':
                im = im.crop(box)
            elif kind == 'overlay':
                ImageDraw.Draw(im).rectangle(box, outline=(40, 230, 130), width=2)
        # Display only. No source/label mutation and no pixel enhancement.
        if kind == 'crop' or q['dataset'] == 'OCR':
            scale = min(600 / im.width, 440 / im.height)
            im = im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))), Image.Resampling.NEAREST)
        buffer = io.BytesIO()
        im.save(buffer, format='PNG')
        return buffer.getvalue()

    def submit(self, payload):
        if payload.get('action') != 'save':
            raise ValueError('This AI review session only saves observations')
        if not str(payload.get('reviewer', '')).startswith('Codex AI'):
            raise ValueError('Use Codex AI as reviewer; this session cannot claim human signoff')
        note = str(payload.get('note', '')).strip()
        if not note or len(note) > 2000:
            raise ValueError('Need an observation/evidence note (max 2000 characters)')
        value = super().submit(payload)
        value['reason'] = note
        value['human_verified'] = False
        self.save()
        return value

    def export(self):
        exported = []
        for iid, decision in self.decisions.items():
            _, _, q = self.sources[iid]
            exported.append(dict(q, review_status=decision['status'], proposed_label=decision['proposed_plate'],
                proposed_bbox_xyxy=decision['proposed_bbox_xyxy'], reviewer=decision['reviewer'],
                evidence=decision['reason'], human_verified=False, reviewed_at_utc=decision['reviewed_at_utc'],
                source='existing review app; AI observation only; not applied to dataset'))
        if exported:
            with self.export_path.open('w', encoding='utf-8-sig', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(exported[0]))
                w.writeheader()
                w.writerows(exported)
        return dict(exported=len(exported), total=len(self.rows), path=str(self.export_path))


def processing_handler(store):
    original = handler_for(store)
    html = (ROOT / 'scripts/vnlp_s3_review_ui.html').read_text(encoding='utf-8')
    html = html.replace('S3 · Duyệt ảnh biển số', 'VNLP + OCR · Kiểm nhãn dataset')
    html = html.replace('VNLP / S3 · Human review', 'VNLP + OCR · Quan sát AI')
    html = html.replace('Quyết định của người duyệt', 'Kết quả quan sát AI')
    html = html.replace('Xem ảnh, bbox và crop rồi chọn kết luận. Không cần nhập lý do hoặc bằng chứng.',
                        'Kết quả AI lưu riêng, chưa áp dụng vào dataset. Ghi bằng chứng cho mỗi ảnh; vẫn cần người duyệt xác nhận.')
    html = html.replace('Chưa chắc chắn · giữ cách ly', 'Chưa xác minh · cần người duyệt')
    html = html.replace('Loại khỏi detection', 'Đề xuất loại ảnh · chưa áp dụng')
    html = html.replace('Bằng chứng S3', 'Queue VNLP + OCR mới').replace('đã đóng băng trong S3', 'từ bản dữ liệu đã kiểm hash')
    html = html.replace('BBox nguồn', 'BBox hiện hành / full OCR crop').replace('Khung bbox nguồn', 'BBox hiện hành (xanh) / full OCR crop')
    html = html.replace('Kiểu xung đột exact', 'Partition · raw label').replace('vnlp-reviewer', 'processing-ai-reviewer')
    html = html.replace('<button class="btn primary" id="export">', '<button class="btn" id="gridOpen">Lưới 12 ảnh</button><button class="btn primary" id="export">')
    html = html.replace('<div class="form-actions">', '<label>Quan sát AI / bằng chứng<textarea id="reviewNote" class="field" placeholder="Ghi điều đọc được và phần chưa chắc chắn"></textarea></label><div class="form-actions">')
    if 'id="reviewNote"' not in html:
        html = html.replace('</form>', '<label>Quan sát AI / bằng chứng<textarea id="reviewNote" class="field" placeholder="Ghi phần đọc được và phần còn chưa chắc"></textarea></label></form>', 1)
    html = html.replace('proposed_bbox_xyxy:$("bbox").value}', 'proposed_bbox_xyxy:$("bbox").value,note:$("reviewNote").value}')
    html = html.replace('$("clearBtn").disabled=!d.reviewer;', '$("clearBtn").disabled=true;$("reviewNote").value=d.reason||"";')
    comparison = '''<section id="enhancementPanel" class="panel" hidden>
<div class="panel-head"><span class="panel-title">So sánh ảnh gốc và bản xử lý thử</span><span id="enhancementSize" class="muted"></span></div>
<div class="enhancement-cards">
<div><label>Gốc · giữ pixel</label><img id="enhOriginal" alt="Crop OCR gốc để đối chiếu"></div>
<div><label>Phóng 4× · bicubic</label><img id="enhResize" alt="Crop OCR phóng bicubic"></div>
<div><label>Tăng tương phản · CLAHE</label><img id="enhContrast" alt="Crop OCR tăng tương phản"></div>
<div><label>Tương phản + làm nét nhẹ</label><img id="enhSharp" alt="Crop OCR làm nét nhẹ"></div>
</div><p class="enhancement-note">Bản xử lý hỗ trợ quan sát; phóng lớn không khôi phục chi tiết đã mất. Nhãn vẫn chờ xác minh.</p></section>'''
    html = html.replace('<div id="content"', comparison + '<div id="content"', 1)
    extra = '''
<style>#enhancementPanel{margin-bottom:16px}.enhancement-cards{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;padding:14px}.enhancement-cards label{display:block;font-size:13px;margin-bottom:8px;color:#d3dedf}.enhancement-cards img{width:100%;height:200px;object-fit:contain;background:#05080d;image-rendering:pixelated}.enhancement-note{padding:0 14px 14px;margin:0;color:#becbce;font-size:13px}@media(max-width:1000px){.enhancement-cards{grid-template-columns:repeat(2,minmax(0,1fr))}}</style>
<style>.review-grid{position:fixed;inset:0;background:#10151d;z-index:99;padding:12px;overflow:auto}.grid-cards{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px}.grid-card{background:#1f2937;border:1px solid #475569;border-radius:7px;padding:8px;color:#f3f4f6;text-align:left}.grid-card img{width:100%;height:145px;object-fit:contain;image-rendering:pixelated;background:#05080d}.grid-card p{margin:4px 0;font-size:12px;overflow-wrap:anywhere}.grid-toolbar{display:flex;gap:10px;align-items:center;margin-bottom:8px}.grid-toolbar button{padding:8px;font-size:13px}</style>
<section id="reviewGrid" class="review-grid" hidden><div class="grid-toolbar"><button id="gridClose">Đóng lưới</button><button id="gridPrev">Trang trước</button><button id="gridNext">Trang sau</button><select id="gridVariant" aria-label="Bản ảnh trong lưới"><option value="crop">Ảnh gốc</option><option value="resize">Phóng bicubic</option><option value="contrast">Tăng tương phản</option><option value="sharp">Tương phản + làm nét</option></select><span id="gridPageLabel"></span><span>Full crop · nhãn nguồn chưa được người duyệt xác minh</span></div><div id="gridCards" class="grid-cards"></div></section>
<script>
const originalShow=show;
show=function(){originalShow();const r=current();$("enhancementPanel").hidden=!r?.enhancement_available;if(!r?.enhancement_available)return;$("enhancementSize").textContent=`Nguồn ${r.width}×${r.height} pixel · output ${r.width*4}×${r.height*4}`;$("enhOriginal").src=media(r,'crop');$("enhResize").src=media(r,'resize');$("enhContrast").src=media(r,'contrast');$("enhSharp").src=media(r,'sharp')};
let gridPage=0;
function showGrid(){const start=gridPage*12;const slice=filtered.slice(start,start+12);const variant=$("gridVariant").value;$("gridPageLabel").textContent=`Trang ${gridPage+1}/${Math.ceil(filtered.length/12)} · ${filtered.length} ảnh`;$("gridCards").innerHTML=slice.map(r=>{const kind=r.enhancement_available?variant:'crop';const label=kind==='crop'?'Gốc':'Bản xử lý';return `<button class="grid-card" data-grid-id="${r.image_id}"><img src="${media(r,kind)}" alt="${label} ${esc(short(r))}"><p>${esc(short(r))} · ${r.dataset} · ${r.partition} · ${label}</p><p>Target: <strong>${esc(r.raw_plate)}</strong> · ${r.width}×${r.height}</p><p>ID: ${r.image_id.slice(0,12)} · ${esc(r.reason_codes)}</p></button>`}).join('');$("gridCards").querySelectorAll('[data-grid-id]').forEach(b=>b.onclick=()=>{$("reviewGrid").hidden=true;select(b.dataset.gridId)});$("gridPrev").disabled=gridPage===0;$("gridNext").disabled=start+12>=filtered.length}
$("gridOpen").onclick=()=>{gridPage=0;$("reviewGrid").hidden=false;showGrid()};$("gridClose").onclick=()=>$("reviewGrid").hidden=true;$("gridNext").onclick=()=>{gridPage++;showGrid()};$("gridPrev").onclick=()=>{gridPage--;showGrid()};
$("gridVariant").onchange=showGrid;
</script>'''
    html = html.replace('</body>', extra + '</body>')
    class Handler(original):
        def _send(self, status, data, content_type):
            if content_type.startswith('text/html'):
                data = html.encode('utf-8')
            if data.startswith(b'\x89PNG'):
                content_type = 'image/png'
            super()._send(status, data, content_type)
    return Handler


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=ROOT / 'artifacts/dataset-review-app-20261005-v001')
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    store = ProcessingReviewStore(args.work)
    server = ThreadingHTTPServer(('127.0.0.1', args.port), processing_handler(store))
    print(f'Existing review UI, current queue: {len(store.rows)} images; http://127.0.0.1:{args.port}/; {store.work}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
