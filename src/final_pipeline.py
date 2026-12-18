import io
import os
import pickle
import time
import numpy as np
import pyarrow.parquet as pq
import lightgbm as lgb
import xgboost as xgb
from joblib import Parallel, delayed
from sklearn.model_selection import KFold
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_v3 import extract_with_template

def build_proto_matrix(feats_list):
    rows = []
    for x in feats_list:
        im = x['img_feats']
        ff = x['formula_info']['feats']
        tpl = x['tpl'] if len(x['tpl']) == 48 else np.zeros(48, dtype=np.float32)
        geom = np.array([
            im[7], im[8]/120.0, im[12], im[17]*2.0, im[18]*2.0, im[19]*2.0, im[20]*2.0,
            im[38], im[42]*3.0, im[43]*3.0, im[44]*3.0,
            im[45], im[46], im[47]*2.0, im[48], im[49], im[51]/4.0, im[52], im[53],
        ], dtype=np.float32)
        chem = np.array([
            ff[0]/4.0, ff[1]/6.0, ff[8]*1.5, ff[10], ff[14]/20.0,
            ff[20]/3.0, ff[21]/3.0, ff[22]/3.0, ff[23]/3.0, ff[25]*1.5,
            ff[26]*2.0, ff[27]*1.5, ff[28]*1.5, ff[35]*2.0, ff[36]*2.0,
            ff[37]/18.0, ff[38]/18.0, ff[39]/18.0,
        ], dtype=np.float32)
        vec = np.concatenate([geom, chem, tpl * 1.5])
        rows.append(vec / (np.linalg.norm(vec) + 1e-9))
    return np.vstack(rows)

def tight_dedup_cands(x, scale_corr=1.0):
    if x['blank'] or not x['cands']:
        return []
    cands = sorted(x['cands'], key=lambda c: c['slot'])
    clusters = []
    for c in cands:
        placed = False
        for cl in clusters:
            if abs(c['val'] - cl[0]['val']) < 0.004:
                cl.append(c)
                placed = True
                break
        if not placed:
            clusters.append([c])

    L_row = x['img_feats'][10] * scale_corr
    L_col = x['img_feats'][11] * scale_corr
    lu = x['img_feats'][5] * scale_corr
    lv = x['img_feats'][6] * scale_corr
    L_max_rc = max(L_row, L_col)
    L_min_rc = min(L_row, L_col)
    ff = x['formula_info']
    area_est = max(ff['area_est'], 1.0)
    z_max = x['img_feats'][2]

    out = []
    for cl in clusters:
        rep = cl[0]
        val = rep['val'] * scale_corr
        slots = set(c['slot'] for c in cl)
        is_row  = float(0 in slots or abs(val - L_row) < 0.015)
        is_col  = float(1 in slots or abs(val - L_col) < 0.015)
        is_u    = float(2 in slots or abs(val - lu) < 0.015)
        is_v    = float(3 in slots or abs(val - lv) < 0.015)
        is_diag = float(4 in slots or 5 in slots)
        is_2x   = float(any(s in slots for s in (6, 7, 8, 9, 16, 17)) or abs(val / (L_row + 1e-9) - 2.0) < 0.025 or abs(val / (lu + 1e-9) - 2.0) < 0.025)
        is_half = float(10 in slots or 11 in slots or abs(val / (L_row + 1e-9) - 0.5) < 0.025)
        is_sq2  = float(12 in slots or abs(val / (L_row + 1e-9) - np.sqrt(2)) < 0.025 or abs(val / (lu + 1e-9) - np.sqrt(2)) < 0.025)
        is_isq2 = float(13 in slots or abs(val / (L_row + 1e-9) - 1/np.sqrt(2)) < 0.025)
        is_sq3  = float(14 in slots or abs(val / (lu + 1e-9) - np.sqrt(3)) < 0.025)
        is_isq3 = float(15 in slots or abs(val / (lu + 1e-9) - 1/np.sqrt(3)) < 0.025)
        is_sub  = float(18 in slots or 19 in slots)
        is_max_rc = float(abs(val - L_max_rc) < 0.015)
        is_min_rc = float(abs(val - L_min_rc) < 0.015)
        is_prim = float(is_row > 0 or is_col > 0 or is_u > 0 or is_v > 0)

        cz  = max(c['c_feats'][16] for c in cl)
        cz2 = max(c['c_feats'][17] for c in cl)
        czh = max(c['c_feats'][18] for c in cl)
        ang_row = min(c['c_feats'][22] for c in cl)
        ang_col = min(c['c_feats'][23] for c in cl)
        fft_h   = max(c['c_feats'][27] for c in cl)

        u_feats = np.array([
            val, float(rep['slot']), float(len(cl)),
            is_row, is_col, is_u, is_v, is_diag, is_prim,
            is_2x, is_half, is_sq2, is_isq2, is_sq3, is_isq3, is_sub,
            is_max_rc, is_min_rc,
            val / (L_row + 1e-9), val / (L_col + 1e-9), val / (lu + 1e-9), val / (lv + 1e-9),
            val / (L_max_rc + 1e-9), val / (L_min_rc + 1e-9),
            val - L_row, val - L_col,
            (val * val) / area_est, (val * L_col) / area_est, (val * L_row) / area_est,
            (val * val) / max(ff['n_atoms'], 1.0),
            cz, cz2, czh, cz2 - cz, cz - czh, cz - z_max,
            ang_row, ang_col, float(ang_row < 4.0), float(ang_col < 4.0),
            fft_h,
        ], dtype=np.float64)
        out.append({'val': val, 'u_feats': u_feats})
    return out

def compute_knn_general(tr_feats, tr_a, tr_proto, q_feats, q_proto, exclude_self_idx=None, Ks=(3, 10)):
    """Strictly leak-free multi-K prototype k-NN from tr_feats -> q_feats."""
    tr_ok = np.array([i for i, x in enumerate(tr_feats) if not x['blank']], dtype=np.int64)
    P_tr = tr_proto[tr_ok]
    sim = q_proto @ P_tr.T

    tr_st = np.array([tr_feats[i]['formula_info']['stoich'] for i in tr_ok])
    tr_lt = np.array([tr_feats[i].get('lat_type', 0) for i in tr_ok])
    q_st  = np.array([x['formula_info']['stoich'] for x in q_feats])
    q_lt  = np.array([x.get('lat_type', 0) for x in q_feats])

    score = sim + 0.35 * (q_st[:, None] == tr_st[None, :]).astype(np.float32) + 0.15 * (q_lt[:, None] == tr_lt[None, :]).astype(np.float32)

    if exclude_self_idx is not None:
        pos_map = {orig_i: pos for pos, orig_i in enumerate(tr_ok)}
        for qi, orig_i in enumerate(exclude_self_idx):
            if orig_i in pos_map:
                score[qi, pos_map[orig_i]] = -1e9

    a_tr  = tr_a[tr_ok]
    r_tr  = np.array([tr_feats[i]['formula_info']['feats'][10] for i in tr_ok])
    lr_tr = np.array([tr_feats[i]['img_feats'][10] for i in tr_ok])
    lc_tr = np.array([tr_feats[i]['img_feats'][11] for i in tr_ok])
    lu_tr = np.array([tr_feats[i]['img_feats'][5]  for i in tr_ok])

    Kmax = max(Ks)
    topk_pos = np.argpartition(-score, Kmax, axis=1)[:, :Kmax]
    out = np.zeros((len(q_feats), 12 * len(Ks)), dtype=np.float64)

    for qi, qx in enumerate(q_feats):
        pos_all = topk_pos[qi]
        sc_all = score[qi, pos_all]
        ord_k = np.argsort(-sc_all)
        pos_all = pos_all[ord_k]
        sc_all = sc_all[ord_k]
        rq = qx['formula_info']['feats'][10]
        lrq = qx['img_feats'][10] if not qx['blank'] else 4.0
        luq = qx['img_feats'][5]  if not qx['blank'] else 4.0

        row_vals = []
        for K in Ks:
            pos = pos_all[:K]
            sc = sc_all[:K]
            w = np.exp((sc - sc[0]) * 12.0)
            w /= (w.sum() + 1e-12)
            aa, rr, lr, lc, lu = a_tr[pos], r_tr[pos], lr_tr[pos], lc_tr[pos], lu_tr[pos]
            a_wmean = float(np.sum(w * aa))
            a_top1 = float(aa[0])
            a_veg = float(np.sum(w * aa * (rq / np.maximum(rr, 0.3))))
            rat_row = aa / np.maximum(lr, 1.0)
            rat_u   = aa / np.maximum(lu, 1.0)
            r_row_w = float(np.sum(w * rat_row))
            r_u_w   = float(np.sum(w * rat_u))
            pred_row = lrq * r_row_w
            pred_u   = luq * r_u_w
            is_2x    = float(np.sum(w * ((np.abs(rat_row - 2.0) < 0.06) | (np.abs(rat_u - 2.0) < 0.06))))
            is_sq2   = float(np.sum(w * ((np.abs(rat_row - np.sqrt(2)) < 0.05) | (np.abs(rat_u - np.sqrt(2)) < 0.05))))
            is_isq2  = float(np.sum(w * ((np.abs(rat_row - 1/np.sqrt(2)) < 0.05) | (np.abs(rat_u - 1/np.sqrt(2)) < 0.05))))
            is_maxrc = float(np.sum(w * (np.abs(aa - np.maximum(lr, lc)) < 0.05)))
            row_vals.extend([a_wmean, a_top1, a_veg, r_row_w, r_u_w, pred_row, pred_u, is_2x, is_sq2, is_isq2, is_maxrc, float(sc[0])])
        out[qi] = row_vals
    return out

def build_priors_general(tr_feats, tr_a, q_feats, loo_a=None):
    global_mean = float(np.mean(tr_a))
    dicts = [({}, {}) for _ in range(9)]
    def get_keys(x):
        ff = x['formula_info']
        lt = x.get('lat_type', 0)
        return (
            ff['formula'], ff['stoich'], ff['heavy_el'], ff['anion_el'],
            (ff['heavy_el'], ff['anion_el']),
            (ff['stoich'], ff['heavy_grp'], ff['anion_grp']),
            (ff['stoich'], lt),
            (ff['stoich'], ff['heavy_grp'], ff['anion_grp'], lt),
            (ff['stoich'], ff['anion_el'], lt),
        )
    for x, y in zip(tr_feats, tr_a):
        ks = get_keys(x)
        for j, k in enumerate(ks):
            d_sum, d_cnt = dicts[j]
            d_sum[k] = d_sum.get(k, 0.0) + float(y); d_cnt[k] = d_cnt.get(k, 0) + 1

    r_dicts = [({}, {}) for _ in range(3)]
    for x, y in zip(tr_feats, tr_a):
        if x['blank'] or x['img_feats'][10] < 1.0: continue
        rat = float(y) / x['img_feats'][10]
        ks = get_keys(x)
        for rj, kj in enumerate([5, 7, 8]):
            d_sum, d_cnt = r_dicts[rj]
            d_sum[ks[kj]] = d_sum.get(ks[kj], 0.0) + rat; d_cnt[ks[kj]] = d_cnt.get(ks[kj], 0) + 1

    out = np.zeros((len(q_feats), 16), dtype=np.float64)
    ms = [1.0, 5.0, 5.0, 5.0, 3.0, 3.0, 5.0, 3.0, 3.0]
    for qi, x in enumerate(q_feats):
        ks = get_keys(x)
        y = float(loo_a[qi]) if loo_a is not None else 0.0
        sub = 1 if loo_a is not None else 0
        vals, cnts = [], []
        for j, k in enumerate(ks):
            d_sum, d_cnt = dicts[j]
            c = d_cnt.get(k, 0) - sub
            if c <= 0: vals.append(global_mean); cnts.append(0.0)
            else:
                s = d_sum.get(k, 0.0) - y
                vals.append((s + ms[j] * global_mean) / (c + ms[j])); cnts.append(float(c))

        L_row = x['img_feats'][10] if not x['blank'] else 4.0
        rat_y = (float(loo_a[qi]) / L_row) if (loo_a is not None and not x['blank'] and L_row >= 1.0) else 0.0
        rat_sub = 1 if (loo_a is not None and not x['blank'] and L_row >= 1.0) else 0
        r_vals = []
        for rj, kj in enumerate([5, 7, 8]):
            d_sum, d_cnt = r_dicts[rj]
            c = d_cnt.get(ks[kj], 0) - rat_sub
            if c <= 0: r_vals.append(1.0)
            else:
                s = d_sum.get(ks[kj], 0.0) - rat_y
                r_vals.append((s + 3.0 * 1.0) / (c + 3.0))
        out[qi] = vals + [cnts[0], cnts[4], cnts[5], cnts[7]] + r_vals
    return out

def make_sample_X(q_feats, priors, knn_f):
    return np.vstack([
        np.concatenate([x['img_feats'], x['formula_info']['feats'], priors[qi], knn_f[qi]])
        for qi, x in enumerate(q_feats)
    ])

def make_cand_dataset(q_feats, q_dedup, priors, knn_f, direct_preds, a_vals=None):
    X_rows, y_bin, y_rel, groups, meta = [], [], [], [], []
    for qi, x in enumerate(q_feats):
        cands = q_dedup[qi]
        if x['blank'] or not cands:
            continue
        base = np.concatenate([x['img_feats'], x['formula_info']['feats'], priors[qi], knn_f[qi]])
        dp = float(direct_preds[qi])
        fm = float(priors[qi, 0]); fc = float(priors[qi, 9])
        nn3_a, nn3_veg, nn3_pr, nn3_pu = knn_f[qi, 0], knn_f[qi, 2], knn_f[qi, 5], knn_f[qi, 6]
        nn10_a, nn10_veg, nn10_pr, nn10_pu = knn_f[qi, 12], knn_f[qi, 14], knn_f[qi, 17], knn_f[qi, 18]

        min_dir_err = min(abs(c['val'] - dp) for c in cands)
        min_nn3_err = min(abs(c['val'] - nn3_pr) for c in cands)
        min_nn10_err = min(abs(c['val'] - nn10_pr) for c in cands)
        max_cz = max(c['u_feats'][30] for c in cands)

        groups.append(len(cands))
        for ci, c in enumerate(cands):
            val = c['val']
            de = abs(val - dp)
            ne3 = abs(val - nn3_pr)
            ne10 = abs(val - nn10_pr)
            extra = np.array([
                dp, val - dp, de, de - min_dir_err, val / (dp + 1e-6),
                val - fm, abs(val - fm), float(fc > 0) * abs(val - fm),
                val - nn3_a, abs(val - nn3_a), val - nn3_veg, abs(val - nn3_veg),
                val - nn3_pr, ne3, ne3 - min_nn3_err, val - nn3_pu, abs(val - nn3_pu),
                val - nn10_a, abs(val - nn10_a), val - nn10_veg, abs(val - nn10_veg),
                val - nn10_pr, ne10, ne10 - min_nn10_err, val - nn10_pu, abs(val - nn10_pu),
                c['u_feats'][30] - max_cz,
            ], dtype=np.float64)
            X_rows.append(np.concatenate([base, c['u_feats'], extra]))
            meta.append((qi, ci, val))
            if a_vals is not None:
                err = abs(val - a_vals[qi])
                y_bin.append(1.0 if err <= 0.025 else 0.0)
                if err <= 0.01: rel = 3
                elif err <= 0.025: rel = 2
                elif err <= 0.08: rel = 1
                else: rel = 0
                y_rel.append(rel)
    X = np.vstack(X_rows)
    if a_vals is not None:
        return X, np.array(y_bin, dtype=np.float64), np.array(y_rel, dtype=np.int32), groups, meta
    return X, groups, meta

def expected_mae_pick(vals, probs):
    p = probs / (probs.sum() + 1e-12)
    diff = np.abs(vals[:, None] - vals[None, :])
    return float(vals[np.argmin(diff @ p)])

def fit_fold_models(tr_feats, tr_a, tr_proto, scale_corr, seed=42):
    tr_dedup = [tight_dedup_cands(x, scale_corr) for x in tr_feats]
    pri_tr = build_priors_general(tr_feats, tr_a, tr_feats, loo_a=tr_a)
    knn_tr = compute_knn_general(tr_feats, tr_a, tr_proto, tr_feats, tr_proto, exclude_self_idx=np.arange(len(tr_feats)))
    X_tr_s = make_sample_X(tr_feats, pri_tr, knn_tr)

    # Inner OOF for direct regressor
    inner_oof = np.zeros(len(tr_feats))
    ikf = KFold(n_splits=5, shuffle=True, random_state=seed + 100)
    for itr, iva in ikf.split(X_tr_s):
        m1 = lgb.LGBMRegressor(objective='mae', n_estimators=600, learning_rate=0.04, num_leaves=31,
                               colsample_bytree=0.7, subsample=0.8, subsample_freq=1, min_child_samples=15,
                               n_jobs=8, random_state=seed, verbose=-1)
        m2 = xgb.XGBRegressor(objective='reg:absoluteerror', n_estimators=600, learning_rate=0.04, max_depth=6,
                              colsample_bytree=0.7, subsample=0.8, min_child_weight=10, tree_method='hist',
                              n_jobs=8, random_state=seed)
        m1.fit(X_tr_s[itr], tr_a[itr]); m2.fit(X_tr_s[itr], tr_a[itr])
        inner_oof[iva] = 0.5 * m1.predict(X_tr_s[iva]) + 0.5 * m2.predict(X_tr_s[iva])

    m_dir1 = lgb.LGBMRegressor(objective='mae', n_estimators=700, learning_rate=0.04, num_leaves=31,
                               colsample_bytree=0.7, subsample=0.8, subsample_freq=1, min_child_samples=15,
                               n_jobs=8, random_state=seed, verbose=-1).fit(X_tr_s, tr_a)
    m_dir2 = xgb.XGBRegressor(objective='reg:absoluteerror', n_estimators=700, learning_rate=0.04, max_depth=6,
                              colsample_bytree=0.7, subsample=0.8, min_child_weight=10, tree_method='hist',
                              n_jobs=8, random_state=seed).fit(X_tr_s, tr_a)

    Xc_tr, yb_tr, yr_tr, g_tr, _ = make_cand_dataset(tr_feats, tr_dedup, pri_tr, knn_tr, inner_oof, tr_a)
    qid_tr = np.repeat(np.arange(len(g_tr)), g_tr)

    m_x6 = xgb.XGBClassifier(n_estimators=1000, learning_rate=0.025, max_depth=6, colsample_bytree=0.6,
                             subsample=0.8, min_child_weight=8, reg_alpha=0.2, reg_lambda=1.5,
                             tree_method='hist', n_jobs=8, random_state=seed, eval_metric='logloss').fit(Xc_tr, yb_tr)
    m_l6 = lgb.LGBMClassifier(n_estimators=1000, learning_rate=0.025, max_depth=6, num_leaves=31,
                              colsample_bytree=0.6, subsample=0.8, subsample_freq=1, min_child_samples=20,
                              reg_alpha=0.2, reg_lambda=1.5, n_jobs=8, random_state=seed, verbose=-1).fit(Xc_tr, yb_tr)
    m_xr = xgb.XGBRanker(objective='rank:ndcg', n_estimators=950, learning_rate=0.028, max_depth=6,
                         colsample_bytree=0.6, subsample=0.8, min_child_weight=8, reg_alpha=0.2, reg_lambda=1.5,
                         tree_method='hist', n_jobs=8, random_state=seed).fit(Xc_tr, yr_tr, qid=qid_tr)
    m_lr = lgb.LGBMRanker(objective='lambdarank', n_estimators=950, learning_rate=0.028, max_depth=6, num_leaves=31,
                          colsample_bytree=0.6, subsample=0.8, subsample_freq=1, min_child_samples=20,
                          reg_alpha=0.2, reg_lambda=1.5, n_jobs=8, random_state=seed, verbose=-1).fit(Xc_tr, yr_tr, group=g_tr)

    return {"dir1": m_dir1, "dir2": m_dir2, "x6": m_x6, "l6": m_l6, "xr": m_xr, "lr": m_lr, "scale_corr": scale_corr}

def predict_with_models(models, tr_feats, tr_a, tr_proto, q_feats, q_proto):
    sc = models["scale_corr"]
    q_dedup = [tight_dedup_cands(x, sc) for x in q_feats]
    pri_q = build_priors_general(tr_feats, tr_a, q_feats, loo_a=None)
    knn_q = compute_knn_general(tr_feats, tr_a, tr_proto, q_feats, q_proto, exclude_self_idx=None)
    X_q_s = make_sample_X(q_feats, pri_q, knn_q)
    q_dir = 0.5 * models["dir1"].predict(X_q_s) + 0.5 * models["dir2"].predict(X_q_s)

    Xc_q, _, meta_q = make_cand_dataset(q_feats, q_dedup, pri_q, knn_q, q_dir, None)
    px6 = models["x6"].predict_proba(Xc_q)[:, 1]
    pl6 = models["l6"].predict_proba(Xc_q)[:, 1]
    sxr = models["xr"].predict(Xc_q)
    slr = models["lr"].predict(Xc_q)

    by_q = {}
    for row_i, (qi, ci, val) in enumerate(meta_q):
        by_q.setdefault(qi, []).append((val, px6[row_i], pl6[row_i], sxr[row_i], slr[row_i]))

    preds_arg = np.zeros(len(q_feats))
    preds_emae = np.zeros(len(q_feats))
    for qi in range(len(q_feats)):
        if qi not in by_q:
            v0 = round(float(q_dir[qi]), 2)
            preds_arg[qi] = preds_emae[qi] = v0
        else:
            items = by_q[qi]
            vals = np.array([t[0] for t in items])
            p1 = np.array([t[1] for t in items]); p1 /= (p1.sum() + 1e-12)
            p2 = np.array([t[2] for t in items]); p2 /= (p2.sum() + 1e-12)
            s3 = np.array([t[3] for t in items]); p3 = np.exp(s3 - s3.max()); p3 /= p3.sum()
            s4 = np.array([t[4] for t in items]); p4 = np.exp(s4 - s4.max()); p4 /= p4.sum()
            p_ens = 0.25 * p1 + 0.25 * p2 + 0.25 * p3 + 0.25 * p4
            preds_arg[qi] = round(float(vals[np.argmax(p_ens)]), 2)
            preds_emae[qi] = round(expected_mae_pick(vals, p_ens), 2)
    return preds_arg, preds_emae

def _parse_a(answer):
    return float(answer.strip().split('\n')[0].split()[0])


def _breakdown(pred, true):
    e = np.abs(np.asarray(pred) - np.asarray(true))
    return {
        'mae': float(e.mean()), 'median': float(np.median(e)),
        'exact': float((e < 1e-6).mean()), 'exact_n': int((e < 1e-6).sum()),
        'le_001': float((e <= 0.0101).mean()), 'le_005': float((e <= 0.0501).mean()),
        'gt_05': int((e > 0.5).sum()),
    }


def _print_breakdown(name, b, n):
    print(f"{name:16s} | MAE={b['mae']:.5f} A | med={b['median']:.4f} | exact={b['exact']:.4f} ({b['exact_n']}/{n}) "
          f"| <=0.01={b['le_001']:.4f} | <=0.05={b['le_005']:.4f} | >0.5={b['gt_05']}")


def _write_csv(path, ids, targets, preds):
    with open(path, 'w') as f:
        f.write("id,target,prediction\n")
        for tid, t, p in zip(ids, targets, preds):
            f.write(f"{tid},{t:.2f},{p:.2f}\n")


def build_submission(pred_csv, sub_dir, time_taken_seconds=None):
    """Package predictions as the JARVIS-Leaderboard submission
    (contributions/<team>/AI-AtomGen-stem_a-c2db-test-mae.csv.zip + metadata.json + run.sh)."""
    import csv, json, zipfile, datetime
    os.makedirs(sub_dir, exist_ok=True)
    csv_name = 'AI-AtomGen-stem_a-c2db-test-mae.csv'
    zip_path = os.path.join(sub_dir, csv_name + '.zip')
    with open(pred_csv, newline='') as f:
        rows = list(csv.reader(f))
    assert rows[0] == ['id', 'target', 'prediction'], rows[0]
    # Deterministic zip (fixed timestamp) so reruns produce byte-identical archives.
    info = zipfile.ZipInfo(csv_name, date_time=(2026, 12, 18, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o644 << 16
    with open(pred_csv, 'rb') as f:
        data = f.read()
    with zipfile.ZipFile(zip_path, 'w') as z:
        z.writestr(info, data)
    meta = {
        "model_name": "Lattice-aware GBDT ensemble (ZNCC lattice extraction + prototype k-NN + candidate ranking)",
        "project_url": "https://github.com/faridf/microscopygpt-stem-tier500",
        "date_submitted": datetime.date.today().strftime("%m-%d-%Y"),
        "author_email": "",
        "database_version": "12-17-2026",
        "team_name": "faridf",
        "language": "python",
        "os": "linux",
        "software_used": "python,numpy,scipy,pillow,pyarrow,scikit-learn,lightgbm,xgboost",
        "hardware_used": "CPU only (8 cores); no GPU required",
        "git_url": ["https://github.com/faridf/microscopygpt-stem-tier500"],
        "time_taken_seconds": {csv_name + '.zip': "" if time_taken_seconds is None else f"{time_taken_seconds:.0f}"},
    }
    with open(os.path.join(sub_dir, 'metadata.json'), 'w') as f:
        json.dump(meta, f, indent=4)
        f.write("\n")
    run_sh = (
        "#!/bin/bash\n"
        "# JARVIS-Leaderboard contribution: reproduces AI-AtomGen-stem_a-c2db-test-mae.csv.zip\n"
        "# by running the full pipeline from scratch (see ../run.sh and ../README.md).\n"
        "set -euo pipefail\n"
        "cd \"$(dirname \"$0\")/..\"\n"
        "./run.sh\n"
    )
    rp = os.path.join(sub_dir, 'run.sh')
    with open(rp, 'w') as f:
        f.write(run_sh)
    os.chmod(rp, 0o755)
    return zip_path, len(rows) - 1


if __name__ == '__main__':
    import json
    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA = os.path.join(ROOT, 'data')
    CACHE = os.path.join(ROOT, 'cache')
    RESULTS = os.path.join(ROOT, 'results')
    SUBMISSION = os.path.join(ROOT, 'submission')
    for d in (CACHE, RESULTS, SUBMISSION):
        os.makedirs(d, exist_ok=True)
    N_JOBS = int(os.environ.get('N_JOBS', '8'))
    t0 = time.time()

    # ------------------------------------------------------------------
    # 0. Feature extraction FROM SCRATCH on the TRAIN split only.
    # ------------------------------------------------------------------
    tr = pq.read_table(os.path.join(DATA, 'train.parquet'),
                       columns=['id', 'image', 'question', 'answer']).to_pylist()
    t_ex = time.time()
    tr_feats = Parallel(n_jobs=N_JOBS)(delayed(extract_with_template)(r['image']['bytes'], r['question']) for r in tr)
    a_true = np.array([_parse_a(r['answer']) for r in tr])
    tr_ids = [r['id'] for r in tr]
    print(f"Extracted features for {len(tr_feats)} TRAIN samples in {time.time() - t_ex:.1f}s", flush=True)
    pickle.dump({"feats": tr_feats, "a_true": a_true, "ids": tr_ids},
                open(os.path.join(CACHE, 'train_feats_v3.pkl'), 'wb'))
    del tr
    tr_proto = build_proto_matrix(tr_feats)
    N = len(tr_feats)

    # ------------------------------------------------------------------
    # 1. Strictly leak-free 5-fold CV on TRAIN (scale calibration, priors,
    #    k-NN prototypes and models are all fitted inside each training fold).
    # ------------------------------------------------------------------
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_arg = np.zeros(N)
    oof_emae = np.zeros(N)
    for fold, (tr_idx, va_idx) in enumerate(kf.split(np.arange(N))):
        sub_tr_f = [tr_feats[i] for i in tr_idx]
        sub_tr_a = a_true[tr_idx]
        sub_tr_p = tr_proto[tr_idx]
        sub_va_f = [tr_feats[i] for i in va_idx]
        sub_va_p = tr_proto[va_idx]

        # Calibrate px_scale strictly inside this training fold!
        rats = [sub_tr_a[j] / sub_tr_f[j]['img_feats'][5] for j in range(len(sub_tr_f))
                if not sub_tr_f[j]['blank'] and abs(sub_tr_a[j] / (sub_tr_f[j]['img_feats'][5] + 1e-9) - 1.0) < 0.01]
        sc = float(np.median(rats)) if rats else 1.0

        models = fit_fold_models(sub_tr_f, sub_tr_a, sub_tr_p, sc, seed=42 + fold)
        pa, pe = predict_with_models(models, sub_tr_f, sub_tr_a, sub_tr_p, sub_va_f, sub_va_p)
        oof_arg[va_idx] = pa
        oof_emae[va_idx] = pe
        print(f"CV Fold {fold} (sc={sc:.6f}): arg={np.abs(pa-a_true[va_idx]).mean():.4f} emae={np.abs(pe-a_true[va_idx]).mean():.4f}", flush=True)

    cv_arg = _breakdown(oof_arg, a_true)
    cv_emae = _breakdown(oof_emae, a_true)
    print("\n================ 5-FOLD CV ON TRAIN (out-of-fold) ================")
    _print_breakdown("CV Argmax", cv_arg, N)
    _print_breakdown("CV ExpMAE", cv_emae, N)
    _write_csv(os.path.join(RESULTS, 'cv_oof_predictions.csv'), tr_ids, a_true, oof_emae)

    # ------------------------------------------------------------------
    # 2. Freeze the model on the FULL train split (3 seeds).
    # ------------------------------------------------------------------
    print("\n--- Training frozen 3-seed ensemble on the full train split ---", flush=True)
    rats_full = [a_true[j] / tr_feats[j]['img_feats'][5] for j in range(N)
                 if not tr_feats[j]['blank'] and abs(a_true[j] / (tr_feats[j]['img_feats'][5] + 1e-9) - 1.0) < 0.01]
    sc_full = float(np.median(rats_full))
    print(f"Full-train calibrated scale_corr = {sc_full:.6f} (px_scale = {0.05*sc_full:.7f})")
    full_models = [fit_fold_models(tr_feats, a_true, tr_proto, sc_full, seed=100 + s) for s in range(3)]

    # ------------------------------------------------------------------
    # 3. Test inference. ONLY id / image / question of test.parquet are read
    #    here: the test 'answer' column is NOT loaded until predictions are
    #    final and written to disk.
    # ------------------------------------------------------------------
    te = pq.read_table(os.path.join(DATA, 'test.parquet'), columns=['id', 'image', 'question']).to_pylist()
    t_te = time.time()
    te_feats = Parallel(n_jobs=N_JOBS)(delayed(extract_with_template)(r['image']['bytes'], r['question']) for r in te)
    te_proto = build_proto_matrix(te_feats)
    te_ids = [r['id'] for r in te]
    del te
    print(f"Extracted features for {len(te_feats)} TEST samples in {time.time() - t_te:.1f}s (no test targets loaded)", flush=True)

    # Predict with 3-seed bagged full-train models (average candidate probabilities across all 3*4=12 models!)
    te_dedup = [tight_dedup_cands(x, sc_full) for x in te_feats]
    pri_te = build_priors_general(tr_feats, a_true, te_feats, loo_a=None)
    knn_te = compute_knn_general(tr_feats, a_true, tr_proto, te_feats, te_proto, exclude_self_idx=None)
    X_te_s = make_sample_X(te_feats, pri_te, knn_te)

    te_dir = np.mean([0.5 * m["dir1"].predict(X_te_s) + 0.5 * m["dir2"].predict(X_te_s) for m in full_models], axis=0)
    Xc_te, _, meta_te = make_cand_dataset(te_feats, te_dedup, pri_te, knn_te, te_dir, None)

    by_q = {}
    for m in full_models:
        px6 = m["x6"].predict_proba(Xc_te)[:, 1]
        pl6 = m["l6"].predict_proba(Xc_te)[:, 1]
        sxr = m["xr"].predict(Xc_te)
        slr = m["lr"].predict(Xc_te)
        tmp = {}
        for row_i, (qi, ci, val) in enumerate(meta_te):
            tmp.setdefault(qi, []).append((val, px6[row_i], pl6[row_i], sxr[row_i], slr[row_i]))
        for qi, items in tmp.items():
            vals = np.array([t[0] for t in items])
            p1 = np.array([t[1] for t in items]); p1 /= (p1.sum() + 1e-12)
            p2 = np.array([t[2] for t in items]); p2 /= (p2.sum() + 1e-12)
            s3 = np.array([t[3] for t in items]); p3 = np.exp(s3 - s3.max()); p3 /= p3.sum()
            s4 = np.array([t[4] for t in items]); p4 = np.exp(s4 - s4.max()); p4 /= p4.sum()
            p_m = 0.25 * p1 + 0.25 * p2 + 0.25 * p3 + 0.25 * p4
            if qi not in by_q:
                by_q[qi] = [vals, p_m / len(full_models)]
            else:
                by_q[qi][1] += p_m / len(full_models)

    te_pred_arg = np.zeros(len(te_ids))
    te_pred_emae = np.zeros(len(te_ids))
    for qi in range(len(te_ids)):
        if qi not in by_q:
            te_pred_arg[qi] = te_pred_emae[qi] = round(float(te_dir[qi]), 2)
        else:
            vals, probs = by_q[qi]
            te_pred_arg[qi] = round(float(vals[np.argmax(probs)]), 2)
            te_pred_emae[qi] = round(expected_mae_pick(vals, probs), 2)

    # Predictions are FINAL here. Persist them (without targets) before any test label is read.
    unlabeled = os.path.join(RESULTS, 'test_predictions_unlabeled.csv')
    with open(unlabeled, 'w') as f:
        f.write("id,prediction\n")
        for tid, p in zip(te_ids, te_pred_emae):
            f.write(f"{tid},{p:.2f}\n")
    t_pred_done = time.time() - t0

    # ------------------------------------------------------------------
    # 4. EVALUATION ONLY: now read the test targets, score the frozen predictions.
    # ------------------------------------------------------------------
    lab = pq.read_table(os.path.join(DATA, 'test.parquet'), columns=['id', 'answer']).to_pylist()
    assert [r['id'] for r in lab] == te_ids
    te_true = np.array([_parse_a(r['answer']) for r in lab])

    print(f"\n================ HELD-OUT TEST RESULTS ({len(te_ids)} samples) ================")
    te_arg = _breakdown(te_pred_arg, te_true)
    te_emae = _breakdown(te_pred_emae, te_true)
    _print_breakdown("TEST Argmax", te_arg, len(te_ids))
    _print_breakdown("TEST ExpMAE", te_emae, len(te_ids))

    # Diagnostic only (uses test targets purely for reporting the candidate-set ceiling)
    te_orac = np.array([min(abs(c['val'] - te_true[i]) for c in te_dedup[i]) if te_dedup[i] else 9.9 for i in range(len(te_ids))])
    print(f"{'TEST Oracle':16s} | MAE={te_orac.mean():.5f} A | <=0.01={(te_orac<=0.0101).mean():.4f} | <=0.05={(te_orac<=0.0501).mean():.4f}")

    e_te = np.abs(te_pred_emae - te_true)
    print("\nWorst 10 held-out test errors (ExpMAE):")
    for i in np.argsort(-e_te)[:10]:
        orac_v = min(te_dedup[i], key=lambda c: abs(c['val'] - te_true[i]))['val'] if te_dedup[i] else -1
        print(f"  {te_ids[i][:28]:28s} f={te_feats[i]['formula_info']['formula']:10s} true={te_true[i]:5.2f} pred={te_pred_emae[i]:5.2f} err={e_te[i]:.4f} orac={orac_v:.2f}")

    pred_csv = os.path.join(RESULTS, 'test_predictions.csv')
    _write_csv(pred_csv, te_ids, te_true, te_pred_emae)
    os.remove(unlabeled)
    total = time.time() - t0
    zip_path, n_sub = build_submission(pred_csv, SUBMISSION, time_taken_seconds=total)

    summary = {
        'n_train': int(N), 'n_test': int(len(te_ids)),
        'cv_5fold_expmae': cv_emae, 'cv_5fold_argmax': cv_arg,
        'test_expmae': te_emae, 'test_argmax': te_arg,
        'test_oracle_mae': float(te_orac.mean()),
        'scale_corr_full_train': sc_full,
        'runtime_seconds_total': total, 'runtime_seconds_until_predictions_final': t_pred_done,
        'submission_rows': n_sub,
    }
    with open(os.path.join(RESULTS, 'metrics.json'), 'w') as f:
        json.dump(summary, f, indent=2)
        f.write("\n")

    print("\n==================== SUMMARY ====================")
    print(f"5-fold CV MAE (train, out-of-fold, ExpMAE): {cv_emae['mae']:.5f} A")
    print(f"Held-out TEST MAE ({len(te_ids)} samples, ExpMAE):   {te_emae['mae']:.5f} A")
    print(f"  median error {te_emae['median']:.4f} A | exact 0.00 A: {100*te_emae['exact']:.1f}% ({te_emae['exact_n']}/{len(te_ids)}) "
          f"| <=0.01 A: {100*te_emae['le_001']:.1f}% | <=0.05 A: {100*te_emae['le_005']:.1f}%")
    print(f"Saved {os.path.relpath(pred_csv, ROOT)} and {os.path.relpath(zip_path, ROOT)} ({n_sub} rows)")
    print(f"Total pipeline time: {total:.1f}s")
