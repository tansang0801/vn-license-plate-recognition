"""Update authored notebook text/config to v002209, preserving trainer flow."""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
p=ROOT/'scripts/build_colab_hardcase_finetune_notebook.py'
s=p.read_text(encoding='utf-8')
for a,b in [('hardcase-finetune-20261016-v001/integration-audit','hardcase-finetune-20261016-v002/integration-audit'),
 ('30.016','30.151'),('30016','30151'),('33.739','33.874'),('33739','33874'),('34.104','34.439'),
 ('75.040','75.380'),('600.320','603.020'),('1.480','4.180'),('supplement-20261014-224825-e23a4c2b.zip','detection_supplement_209_20261016_v002.zip'),
 ('supplement-20261014-v001','supplement-20261016-v002'),('merged-hardcases-20261016-v001','merged-hardcases-20261016-v002'),
 ('hardcases74-s20261007-20261016-v001','hardcases209-s20261007-20261016-v002'),
 ('74 ảnh','209 ảnh'),('74ảnh','209ảnh'),('74 bổ sung','209 bổ sung'),('74 supplemental/304bbox','209 supplemental/639bbox'),
 ('74 ảnh/304 bbox','209 ảnh/639 bbox'),('209 ảnh bổ sung/304 bbox','209 ảnh bổ sung/639 bbox'),
 ('/304bbox','/639bbox'),("len(CTX['supplement_rows']),'ảnh /304bbox'","len(CTX['supplement_rows']),'ảnh /639bbox'"),
 ("'supplement':74","'supplement':209"),("[:-74]","[:-209]")]: s=s.replace(a,b)
s=s.replace('209 ảnh\nđều có biển; chưa có ảnh nền nhãn rỗng hay tập hard-case độc lập.',
'''Gói209 =74ảnh cũ đã duyệt +135ảnh mới có nhãn định vị AI, không suy thành đã duyệt từngbbox.
Giữ50cờ nhãnnháp,5ảnh từngloại đãđưa lại,14cờ pHash gần validation/test/cùngnhóm.
Không tựlọc hoặc đổi các cờ thành nhãn sạch. Chưa có ảnh nền nhãn rỗng hay tập hard-case độc lập.''')
s=s.replace('74ảnh cũ đã duyệt','74 ảnh cũ đã duyệt')
s=s.replace('Giữ membership/group cũ và các quyết định duyệt. Không đưa 16 ảnh thiếu bbox,',
'''Gói209 đã gồm74ảnh cũ: chỉ nạp ZIP209mộtlần, không cộng thêm ZIP74.
Giữ membership/group cũ và trạng thái nguồn. Gói74 cũ đã để riêng16ảnh thiếu bbox,''')
s=s.replace('Số lượng bắt buộc 30.151 train/3.723 val, 209 supplemental/639bbox.',
'''Số lượng bắt buộc 30.151 train/3.723 val,209 supplemental/639bbox.
14cờ eval/related vẫn nằm trong train theo ZIP đã chọn; đây chưa phải kết luận trùng,
nhưng không được khẳng định validation độc lập hoàn toàn. Không đọc test để rà bằng mắt.''')
s=s.replace("[:4]+CTX['supplement_rows'][:6]", "[:4]+CTX['supplement_rows'][:3]+CTX['supplement_rows'][74:80]")
s=s.replace('4 ảnh train cũ +6 ảnh bổ sung +1 validation','4 ảnh train cũ +3 ảnh bổ sung cũ +6 ảnh mới +1 validation')
s=s.replace("'train':CTX['supplement_rows'][:2]", "'train':[CTX['supplement_rows'][0],CTX['supplement_rows'][74]]")
s=s.replace('đưa ảnh vào preview bắtbuộc','đưa ảnh vào preview bắtbuộc')
s=s.replace("print('Không mở test. Semantic QA parent vẫn pending.')", "print('Không mở test. Parent QA pending; bổ sung giữ50draft/5reincluded/14overlap flags.')\npr.json_write(CTX['work']/'source-review-flags.json',INTEGRATION_AUDIT['source_review_flags'])\ndisplay(pd.DataFrame(INTEGRATION_AUDIT['source_review_flags']))")
s=s.replace("cells[15].source+='", "cells[15].source+='Ảnh mới có50nhãn nháp,5ảnh đưa lại và14cờgần eval; xác nhậnpreview không được ghi thành tất cả nhãn đã được duyệt. ")
s=s.replace('các quyết định duyệt','trạng thái nguồn')
s=s.replace('snapshot, không tự sửa/loại', 'snapshot, không tự sửa/loại')
p.write_text(s,encoding='utf-8')
print(p)
