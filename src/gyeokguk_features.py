from typing import Dict

import saju_engine as se


def extract_gyeokguk_school_features(c: se.SajuChart, nf: Dict[str, float]) -> Dict[str, float]:
    dm_s = c.day[0]
    pillars = [c.year, c.month, c.day] + ([c.hour] if c.hour else [])
    surface_stems = [p[0] for i, p in enumerate(pillars) if i != 2]
    tgs = [se.ten_god_idx(dm_s, s) for s in surface_stems]
    tg_set = set(tgs)
    b_tgs = [se.ten_god_idx(dm_s, se.BRANCH_MAIN_STEM[p[1]]) for p in pillars]
    all_tg = set(tgs + b_tgs)
    m_hidden = {hs for hs, _ in se.BRANCH_HIDDEN_STEMS[c.month[1]]}
    tugan = 1.0 if any((s in m_hidden for s in surface_stems)) else 0.0
    f = {'gk_type': nf['gyeokguk_tg'], 'gk_tugan': tugan, 'gk_sanggwan_gyeongwan': 1.0 if 3 in all_tg and 7 in all_tg and (9 not in all_tg) else 0.0, 'gk_hyosin_talsik': 1.0 if 8 in all_tg and 2 in all_tg and (4 not in all_tg) else 0.0, 'gk_gungeop_jaengjae': 1.0 if nf['tgg_0'] > 0.35 and (4 in all_tg or 5 in all_tg) and (nf['tgg_1'] < 0.1) else 0.0, 'gk_gwansal_honjap': 1.0 if 6 in all_tg and 7 in all_tg else 0.0, 'gk_jae_geuk_in': 1.0 if (4 in all_tg or 5 in all_tg) and (8 in all_tg or 9 in all_tg) and (7 not in all_tg) else 0.0, 'gk_siksin_jesal': 1.0 if 2 in all_tg and 6 in all_tg else 0.0, 'gk_salin_sangsaeng': 1.0 if 6 in all_tg and (8 in all_tg or 9 in all_tg) else 0.0, 'gk_gwanin_sangsaeng': 1.0 if 7 in all_tg and 9 in all_tg else 0.0, 'gk_sanggwan_paein': 1.0 if 3 in all_tg and 9 in all_tg else 0.0, 'gk_siksin_saengjae': 1.0 if (2 in all_tg or 3 in all_tg) and (4 in all_tg or 5 in all_tg) else 0.0}
    f['gk_net_quality'] = f['gk_tugan'] + f['gk_siksin_jesal'] + f['gk_salin_sangsaeng'] + f['gk_gwanin_sangsaeng'] + f['gk_sanggwan_paein'] + f['gk_siksin_saengjae'] - f['gk_sanggwan_gyeongwan'] - f['gk_hyosin_talsik'] - f['gk_gungeop_jaengjae'] - f['gk_gwansal_honjap'] - f['gk_jae_geuk_in']
    return f
