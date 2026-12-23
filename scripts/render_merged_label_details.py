from pathlib import Path
import json
from PIL import Image,ImageDraw,ImageFont,ImageOps
ROOT=Path(r'D:\TLCN\derived\vnlp-archive9-yolo\20261007-v001')
OUT=Path('artifacts/merged-label-check-20261008-v001')
manifest={r['sample_id']:r for r in json.loads((OUT/'visual-manifest.json').read_text())}
regions={'N039':(1300,400,1920,1080),'N062':(1200,0,1920,420),'N072':(1200,430,1920,1080),
         'N085':(950,340,1450,630),'N094':(1080,350,1460,680),'N097':(740,380,1100,700),
         'V024':(130,195,500,430),'N085-box6':(650,350,780,440)}
font=ImageFont.truetype(r'C:\Windows\Fonts\arial.ttf',20)
for sid,crop in regions.items():
    r=manifest[sid.split('-')[0]];assert r['partition']!='test'
    im=Image.open(ROOT/r['image']).convert('RGB');d=ImageDraw.Draw(im)
    for b in r['boxes_xyxy']:d.rectangle(b,outline='red',width=2)
    roi=im.crop(crop);fit=ImageOps.contain(roi,(900,800),Image.Resampling.NEAREST)
    canvas=Image.new('RGB',(fit.width,fit.height+35),'white');canvas.paste(fit,(0,35));ImageDraw.Draw(canvas).text((5,5),sid+' existing labels only (red)',font=font,fill='black')
    canvas.save(OUT/(sid+'-detail.png'))
