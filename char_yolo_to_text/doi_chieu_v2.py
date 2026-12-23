import csv, os, sys, collections, difflib
sys.path.insert(0, r'D:\ChatGPT\TLCN-KLTN\char_yolo_to_text')
from plate_chars import decode, read_yolo_label

DS = r'C:\Users\PC\Downloads\plate-ocr.v1i.yolov11'
V2 = r'D:\ChatGPT\TLCN-KLTN\char_yolo_to_text\out_20261116_v2'
OUT = r'D:\ChatGPT\TLCN-KLTN\char_yolo_to_text'

_p = os.path.join(V2, 'labels_vn_clean.csv')
_first = open(_p, encoding='utf8').readline()
DELIM = '\t' if _first.count('\t') > _first.count(',') else ','
print('delim', repr(DELIM))
rows = list(csv.DictReader(open(_p, encoding='utf8'), delimiter=DELIM))
print('cols', list(rows[0].keys()), 'n', len(rows))
split_col = 'split_goc' if 'split_goc' in rows[0] else [c for c in rows[0] if 'split' in c][0]

res = []
cnt = collections.Counter()
by_src = collections.defaultdict(collections.Counter)
for r in rows:
    img = r['image']                      # vd train/images/xxx.jpg
    split = img.split('/')[0]
    lbl = os.path.join(DS, split, 'labels', os.path.basename(img)[:-4] + '.txt')
    dets = read_yolo_label(lbl)
    d = decode(dets)
    ds_text = ''.join(d.lines) if d.lines else ''
    ds_raw = d.raw.replace('|', '')
    t = r['text']
    if t == ds_raw:
        kind = 'giong_nhan_dataset'
    else:
        sm = difflib.SequenceMatcher(None, ds_raw, t)
        ops = [o for o in sm.get_opcodes() if o[0] != 'equal']
        if len(ds_raw) == len(t) and len(ops) == 1:
            kind = 'doi_1_ky_tu'
        elif len(ds_raw) == len(t):
            kind = 'doi_nhieu_ky_tu'
        elif len(t) > len(ds_raw):
            kind = 'v2_them_ky_tu'
        else:
            kind = 'v2_bot_ky_tu'
    cnt[kind] += 1
    by_src[r.get('source', '?')][kind] += 1
    res.append(dict(image=img, split=split, source=r.get('source', ''), v2_text=t, dataset_raw=ds_raw,
                    dataset_lines=d.raw, kind=kind, note=r.get('note', '')))
print(cnt)
for s, c in by_src.items():
    print(s, dict(c), sum(c.values()))
# theo split
sp = collections.defaultdict(collections.Counter)
for x in res:
    sp[x['split']][x['kind']] += 1
for s, c in sp.items():
    print(s, dict(c), sum(c.values()))
diffs = [x for x in res if x['kind'] != 'giong_nhan_dataset']
with open(os.path.join(OUT, 'doi_chieu_v2_vs_dataset_20261117.tsv'), 'w', encoding='utf8', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(res[0]), delimiter='\t')
    w.writeheader(); w.writerows(diffs)
# phân loại kiểu đổi 1 ký tự
sub = collections.Counter()
for x in diffs:
    a, b = x['dataset_raw'], x['v2_text']
    if len(a) == len(b):
        for p, q in zip(a, b):
            if p != q:
                sub[(p, q)] += 1
print('thay the (dataset->v2):', sub.most_common(25))
print('len dist diff:', collections.Counter(len(x['v2_text']) - len(x['dataset_raw']) for x in diffs))
# dataset images not in v2 and not rejected/foreign
allr = list(csv.DictReader(open(os.path.join(V2, 'all.tsv'), encoding='utf8'), delimiter='\t'))
inclean = {r['image'] for r in rows}
print('all.tsv', len(allr), 'columns', list(allr[0].keys())[:12])
for x in diffs[:15]:
    print(x['kind'], x['dataset_lines'], '->', x['v2_text'], x['source'], x['note'][:40])
