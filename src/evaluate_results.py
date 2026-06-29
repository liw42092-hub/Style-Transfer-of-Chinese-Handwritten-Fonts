import argparse,json
from pathlib import Path
from PIL import Image
import numpy as np
from common import root,json_dump
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--project_root',default='.');p.add_argument('--writer_id',default='writer_001');a=p.parse_args();r=root(a.project_root);gen=r/f'outputs/inference/{a.writer_id}';gt=r/f'data/personal/{a.writer_id}/test_gt';rows=[]
 for f in gen.glob('*.png'):
  g=gt/f.name
  if g.exists():
   x=np.asarray(Image.open(f).convert('L'),float);y=np.asarray(Image.open(g).convert('L'),float);rows.append({'char':f.stem,'mae':float(abs(x-y).mean())})
 report={'n_gt':len(rows),'mae':float(np.mean([x['mae'] for x in rows])) if rows else None};json_dump(r/'outputs/eval/eval_report.json',report);(r/'outputs/eval/eval_table.csv').write_text('char,mae\n'+'\n'.join(f"{x['char']},{x['mae']}" for x in rows),encoding='utf8');print(report)
