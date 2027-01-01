# -*- coding: utf-8 -*-
"""Warp-sampling ablation for E_depth on the 15 seed-0 real scenes (base models):
bilinear sampling (published) vs nearest-neighbour sampling of the depth warp and of
the edge-map warp. Report E_depth / IGC and rank correlation."""
import json, os, sys, glob
from multiprocessing import Pool
import numpy as np
from PIL import Image
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.dirname(HERE)
sys.path.insert(0,HERE); import igc_metrics as M
PAIRS=r'E:/WorkBuddyEnv/runs_3dgs/pairs'

def _nearest(img,u,v):
    h,w=img.shape[:2]
    ui=np.rint(u).astype(np.int64); vi=np.rint(v).astype(np.int64)
    ok=(ui>=0)&(ui<w)&(vi>=0)&(vi<h)
    uc=np.clip(ui,0,w-1); vc=np.clip(vi,0,h-1)
    return img[vc,uc]*ok

def run(scene):
    d=os.path.join(PAIRS,scene+'__base_s0')
    meta=json.load(open(os.path.join(d,'meta.json'),encoding='utf-8'))
    acc={'v1':[], 'nn':[], 'v1_ed':[], 'nn_ed':[]}
    for vw in meta['views']:
        i=vw['idx']
        L=np.asarray(Image.open(os.path.join(d,'%03d_L.png'%i)),dtype=np.float64)/255.0
        R=np.asarray(Image.open(os.path.join(d,'%03d_R.png'%i)),dtype=np.float64)/255.0
        zL=np.load(os.path.join(d,'%03d_zL.npy'%i)).astype(np.float64)
        zR=np.load(os.path.join(d,'%03d_zR.npy'%i)).astype(np.float64)
        cfg=M.StereoConfig(baseline=meta['baseline_world'],fx=meta['fx'],weights=(0.4,0.3,0.3),tail_fraction=0.02,tail_weight=0.7)
        r0=M.igc_score(L,R,zL,zR,cfg); acc['v1'].append(r0['igc_score']); acc['v1_ed'].append(r0['E_disp'])
        h,w=zL.shape
        u,vv=np.meshgrid(np.arange(w,dtype=np.float64),np.arange(h,dtype=np.float64))
        dL=M.depth_to_disparity(zL,cfg); dR=M.depth_to_disparity(zR,cfg)
        zr=_nearest(zR,u-dL,vv); ok=(zr>cfg.eps)&(u-dL>=0)&(u-dL<w)
        e=np.where(ok,np.abs(zL-zr)/np.maximum(zL,cfg.eps),0.0)
        zl=_nearest(zL,u+dR,vv); okr=(zl>cfg.eps)&(u+dR>=0)&(u+dR<w)
        er=np.where(okr,np.abs(zR-zl)/np.maximum(zR,cfg.eps),0.0)
        nmax=max(1,int(ok.sum())+int(okr.sum())); ed_nn=float((e.sum()+er.sum())/nmax)
        # E_occ with nearest warp too: recompute via occlusion fn replacing _sample
        orig=M._sample
        M._sample=_nearest
        _,m_occ=M.occlusion_boundary_mismatch(L,R,zL,zR,cfg)
        M._sample=orig
        _,m_occ_b=M.occlusion_boundary_mismatch(L,R,zL,zR,cfg)
        md=0.5*(e+er)
        heat=0.7*md+0.3*m_occ
        k=max(1,int(round(cfg.tail_fraction*heat.size)))
        tail=float(np.partition(heat.ravel(),-k)[-k:].mean())
        acc['nn_ed'].append(ed_nn); acc['nn'].append(0.3*(0.7*ed_nn+0.3*r0['E_occ'])+0.7*tail)
    out={'scene':scene}
    for k,x in acc.items(): out[k]=float(np.mean(x))
    return out

if __name__=='__main__':
    scenes=[os.path.basename(p)[:-len('__base_s0')] for p in sorted(glob.glob(os.path.join(PAIRS,'*__base_s0')))]
    with Pool(min(11,len(scenes))) as pool: res=pool.map(run,scenes)
    json.dump({'scenes':res}, open(os.path.join(ROOT,'results','warp_ablation.json'),'w'), indent=1)
    for r in res: print("%-10s v1 %.4f nn %.4f | Edepth %.4f -> %.4f"%(r['scene'],r['v1'],r['nn'],r['v1_ed'],r['nn_ed']))
