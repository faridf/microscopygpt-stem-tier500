import io
import os
import pickle
import time
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from joblib import Parallel, delayed
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features_v2 import extract_sample, _PIX_XY

def extract_with_template(img_bytes, question, px_scale=0.05):
    res = extract_sample(img_bytes, question, px_scale=px_scale)
    if res['blank'] or res['is_1d']:
        res['tpl'] = np.zeros(256, dtype=np.float32)
        return res
    # Recompute aligned 16x16 unit-cell template from primary basis (fast: <1ms)
    # Wait: we didn't store u_px, v_px in res; let's compute them cleanly from img_feats?
    # Better: compute a rotation/scale-invariant 16x16 radial+angular FFT descriptor AND 16x16 intensity histogram!
    img = np.array(Image.open(io.BytesIO(img_bytes)), dtype=np.float64)
    im_n = (img - img.mean()) / (img.std() + 1e-9)
    # 1) 16-bin intensity quantile/histogram (captures Z-contrast & packing density!)
    hist = np.histogram(im_n, bins=np.linspace(-2.5, 3.5, 17))[0].astype(np.float32)
    hist /= (hist.sum() + 1e-9)
    # 2) Radial power spectrum in 32 log-spaced/linear frequency bins (captures spacing & PSF)
    F = np.abs(np.fft.fftshift(np.fft.fft2(im_n)))
    yy, xx = np.mgrid[0:256, 0:256]
    rr = np.hypot(yy - 128, xx - 128)
    rad_prof = np.array([F[(rr >= r) & (rr < r + 2)].mean() for r in range(2, 66, 2)], dtype=np.float32)
    rad_prof /= (np.linalg.norm(rad_prof) + 1e-9)
    res['tpl'] = np.concatenate([hist, rad_prof])  # 48-dim scale/shift/rot-invariant image descriptor
    return res

if __name__ == '__main__':
    # Standalone feature extraction (train split only). Paths are relative to the repo root.
    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    tr = pq.read_table(os.path.join(ROOT, 'data', 'train.parquet'),
                       columns=['id', 'image', 'question', 'answer']).to_pylist()
    t0 = time.time()
    feats = Parallel(n_jobs=8)(delayed(extract_with_template)(r['image']['bytes'], r['question']) for r in tr)
    dt = time.time() - t0
    a_true = np.array([float(r['answer'].strip().split('\n')[0].split()[0]) for r in tr])
    print(f"Extracted v3 (with image descriptor) for {len(feats)} train samples in {dt:.2f}s")
    os.makedirs(os.path.join(ROOT, 'cache'), exist_ok=True)
    pickle.dump({"feats": feats, "a_true": a_true, "ids": [r['id'] for r in tr]},
                open(os.path.join(ROOT, 'cache', 'train_feats_v3.pkl'), 'wb'))
