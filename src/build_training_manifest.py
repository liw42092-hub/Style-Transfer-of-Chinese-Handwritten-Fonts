from preprocess import public_manifest
from common import root
import argparse
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--project_root',default='.');a=p.parse_args();print(public_manifest(root(a.project_root)))
