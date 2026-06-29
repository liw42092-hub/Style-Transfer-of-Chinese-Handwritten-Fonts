import argparse,shutil
from common import root
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--project_root',default='.');p.add_argument('--writer_id',default='writer_001');a=p.parse_args();r=root(a.project_root);src=r/f'outputs/inference/{a.writer_id}';files=list(src.glob('*.png')); shutil.copy2(files[0],r/'outputs/final_demo_grid.png') if files else print('Run inference first.')
