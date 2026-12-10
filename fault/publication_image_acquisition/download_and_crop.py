from pathlib import Path
import json, io, time, requests
from PIL import Image
root=Path(__file__).resolve().parent
rows=json.loads((root/'manifest.json').read_text()); cache=root/'original_figures';cache.mkdir(exist_ok=True)
report=[]
for r in rows:
    try:
        url=r['image_url']; src=cache/(url.split('/')[-1]);
        if not src.exists():
            res=requests.get(url,timeout=90,headers={'User-Agent':'Mozilla/5.0 (research figure acquisition)'});res.raise_for_status(); Image.open(io.BytesIO(res.content)).verify();src.write_bytes(res.content);time.sleep(0.4)
        with Image.open(src) as image:
            w,h=image.size; pw,ph=r['preview_width'],r['preview_height'];
            if abs(w/h-pw/ph)/(pw/ph)>0.04: raise ValueError('Figure aspect ratio differs from inspected preview; inspect manually')
            x0,y0,x1,y1=r['crop_pixels']; box=(round(x0*w/pw),round(y0*h/ph),round(x1*w/pw),round(y1*h/ph));
            out=root/r['class_id']/r['role'];out.mkdir(parents=True,exist_ok=True); image.crop(box).convert('RGB').save(out/(r['sample_id']+'.png'))
        report.append({'sample_id':r['sample_id'],'status':'downloaded_crop_needs_visual_QA'})
    except Exception as e: report.append({'sample_id':r['sample_id'],'status':'failed','error':str(e)})
    print(report[-1])
(root/'download_report.json').write_text(json.dumps(report,indent=2));print('Successful:',sum(x['status'].startswith('downloaded') for x in report),'/',len(report))
