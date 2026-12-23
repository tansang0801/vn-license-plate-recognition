"""Read-only verification of prepared BDD review artifacts and local review API."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import Image
from scripts.hard_case_review import HardCaseStore


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--artifact', type=Path, required=True)
    parser.add_argument('--api', default='http://127.0.0.1:8767')
    args = parser.parse_args()
    receipt = json.loads((args.root / 'receipt.json').read_text(encoding='utf-8'))
    chosen = json.loads((args.root / 'selected.json').read_text(encoding='utf-8'))
    store = HardCaseStore(args.root / 'review')
    state = store.state()
    checks = {
        'receipt_pending_review': receipt['status'] == 'PREPARED_FOR_HUMAN_REVIEW_NOT_TRAINING_READY',
        '500_images': len(chosen) == len(state['rows']) == 500,
        '500_unique_scene_prefixes': len({r['group_id'] for r in state['rows']}) == 500,
        'zero_decisions': not state['decisions'],
        '500_pending': state['counts']['pending'] == 500,
        'no_label_files': not any((args.root / 'review/labels').rglob('*.txt')),
        'no_export_files': not any((args.root / 'review/exports').iterdir()),
        '25_contact_sheets': len(list((args.root / 'contact-sheets').glob('*.jpg'))) == 25,
        'sources_train_only': all('/images/100k/train/' in Path(r['source_path']).as_posix() for r in chosen),
        'selected_source_hashes': all(sha(r['source_path']) == r['source_sha256'] for r in chosen),
        'protected_originals_unchanged': all(sha(p) == h for p, h in receipt['protected_before_after_sha256'].items()),
        'no_training': receipt['training'] is False and receipt['human_reviewed'] == 0,
    }
    for row in state['rows']:
        payload = store.media(row['image_id'])
        with Image.open(args.root / 'review' / row['relative_path']) as im:
            im.verify()
        assert hashlib.sha256(payload).hexdigest() == row['image_sha256']
        assert row['provenance'][0]['original_split'] == 'train'
        assert all(p.get('confirmed_false_positive') is False for s in row['suggestions'] for p in s['boxes'])
    checks['all_snapshots_decodable_hashed_and_suggestions_unapproved'] = True
    with urlopen(args.api + '/api/state', timeout=15) as response:
        remote = json.load(response)
    checks['api_root_matches'] = Path(remote['root']).resolve() == (args.root / 'review').resolve()
    checks['api_500_pending'] = remote['counts']['pending'] == 500 and not remote['decisions']
    checks['api_rows_match_saved_manifest'] = remote['rows'] == state['rows']
    checks['api_shows_52_overlap_flags'] = sum(any(p.get('needs_overlap_review') for p in r['provenance']) for r in remote['rows']) == 52
    with urlopen(args.api, timeout=15) as response:
        checks['ui_html_served'] = response.status == 200 and 'Vẽ crop nền' in response.read().decode('utf-8')
    iid = state['rows'][0]['image_id']
    with urlopen(args.api + '/media/' + iid, timeout=15) as response:
        checks['api_media_hash'] = hashlib.sha256(response.read()).hexdigest() == state['rows'][0]['image_sha256']
    try:
        request = Request(args.api + '/api/export', data=b'{}', headers={'Content-Type': 'application/json'})
        with urlopen(request, timeout=15):
            checks['unreviewed_export_blocked'] = False
    except HTTPError as error:
        error_json = json.loads(error.read())
        checks['unreviewed_export_blocked'] = error.code == 400 and 'chưa duyệt' in error_json['error']
    checks['export_attempt_created_nothing'] = not any((args.root / 'review/exports').iterdir())
    report = {'checks': checks, 'all_pass': all(checks.values()), 'scope': 'File integrity, decoding, API and approval guard; not visual inspection of all images or model-quality evaluation.'}
    (args.artifact / 'verification.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report['all_pass']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
