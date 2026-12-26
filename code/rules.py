"""Rule definitions beyond the calendar engine: monthly timing, family events, chart structures."""
from typing import Dict
import calendar_engine as se

def wolun_features(c: se.SajuChart, nf: Dict[str, float], w_s: int, w_b: int) -> Dict[str, float]:
    dm_s, dm_b = c.day
    yb = c.year[1]
    tg_s = se.ten_god_idx(dm_s, w_s)
    tg_b = se.ten_god_idx(dm_s, se.BRANCH_MAIN_STEM[w_b])
    grp_s, grp_b = tg_s // 2, tg_b // 2
    fav_groups = {1, 2, 3} if nf["is_singang"] > 0.5 else {0, 4}

    spouse = 0.0
    if c.gender == "M":
        spouse = 1.0 if (grp_s == 2 or grp_b == 2) else 0.0
    elif c.gender == "F":
        spouse = 1.0 if (grp_s == 3 or grp_b == 3) else 0.0

    return {
        "wol_clash_day_branch": 1.0 if se.BRANCH_CLASH.get(dm_b) == w_b else 0.0,
        "wol_combine_day_branch": 1.0 if se.BRANCH_SIX_COMBINE.get(dm_b) == w_b else 0.0,
        "wol_stem_combine_dm": 1.0 if se.STEM_COMBINE.get(dm_s) == w_s else 0.0,
        "wol_punish_day": 1.0 if (dm_b, w_b) in se.PUNISHMENT_PAIRS else 0.0,
        "wol_cheonguk_jichung_day": 1.0 if (se.STEM_CLASH.get(dm_s) == w_s and se.BRANCH_CLASH.get(dm_b) == w_b) else 0.0,
        "wol_spouse_star": spouse,
        "wol_dohwa": 1.0 if (w_b == se.DOHWA_MAP[yb] or w_b == se.DOHWA_MAP[dm_b]) else 0.0,
        "wol_favorable_eokbu": (1.0 if grp_s in fav_groups else 0.0) * 0.4 + (1.0 if grp_b in fav_groups else 0.0) * 0.6,
        "wol_officer_star": 1.0 if (grp_s == 3 or grp_b == 3) else 0.0,
        "wol_cheoneul": 1.0 if w_b in se.CHEONEUL_MAP[dm_s] else 0.0,
    }

def yukchin_year_features(c: se.SajuChart, nf: Dict[str, float], cal_yr: int) -> Dict[str, float]:
    se_s, se_b = se.year_pillar_for_calendar_year(cal_yr)
    dm_s, dm_b = c.day
    mb = c.month[1]
    yb = c.year[1]
    tg_s = se.ten_god_idx(dm_s, se_s)
    tg_b = se.ten_god_idx(dm_s, se.BRANCH_MAIN_STEM[se_b])
    g_s, g_b = tg_s // 2, tg_b // 2

    # Child star: Men -> 관성(3); Women -> 식상(1)
    child_star = (1.0 if (g_s == 3 or g_b == 3) else 0.0) if c.gender == "M" else (1.0 if (g_s == 1 or g_b == 1) else 0.0)
    return {
        "se_pyeonjae_father": 1.0 if (tg_s == 4 or tg_b == 4) else 0.0,       # 편재 (부성)
        "se_bigeop_geukbu": 1.0 if (g_s == 0 or g_b == 0) else 0.0,           # 비겁 (극부/재성극)
        "se_jeongin_mother": 1.0 if (tg_s == 9 or tg_b == 9) else 0.0,        # 정인 (모성)
        "se_jaeseong_geukmo": 1.0 if (g_s == 2 or g_b == 2) else 0.0,         # 재성 (재극인/극모)
        "se_clash_month_parents": 1.0 if se.BRANCH_CLASH.get(mb) == se_b else 0.0, # 월지충 (부모궁충)
        "se_clash_day": 1.0 if se.BRANCH_CLASH.get(dm_b) == se_b else 0.0,
        "se_samjae": 1.0 if se_b in se.SAMJAE_MAP[yb] else 0.0,
        "se_child_star": child_star,                                           # 자식성운 (남:관성, 여:식상)
        "se_combine_day": 1.0 if se.BRANCH_SIX_COMBINE.get(dm_b) == se_b else 0.0,
    }

def extract_gyeokguk_school_features(c: se.SajuChart, nf: Dict[str, float]) -> Dict[str, float]:
    """
    Explicit 자평진전 격국론 (Monthly Pattern + 성패/상신/파격) indicators:
    - Exact 10-category Monthly Pattern (정관격, 편관격, 정재격, 편재격, 식신격, 상관격, 정인격, 편인격, 건록격, 양인격)
    - 투간 (monthly hidden stem appears in heavenly stems -> 격국 성립)
    - Classic 파격 (pattern-breaking) combinations:
      * 상관견관 (Hurting Officer clashing Direct Officer)
      * 효신탈식 (Indirect Resource destroying Eating God)
      * 군겁쟁재 (Rob Wealth/Peers overwhelming Wealth)
      * 관살혼잡 (Both Direct Officer and Seven Killings strong)
      * 재극인 (Wealth destroying Resource)
    - Classic 성격 (pattern-completing) combinations:
      * 식신제살 (Eating God controlling Seven Killings)
      * 살인상생 (Seven Killings generating Resource)
      * 관인상생 (Direct Officer generating Resource)
      * 상관패인 (Hurting Officer tempered by Resource)
      * 식신생재 (Eating God generating Wealth)
    """
    dm_s = c.day[0]
    pillars = [c.year, c.month, c.day] + ([c.hour] if c.hour else [])
    surface_stems = [p[0] for i, p in enumerate(pillars) if i != 2]
    tgs = [se.ten_god_idx(dm_s, s) for s in surface_stems]
    tg_set = set(tgs)
    # Also include branch main stems
    b_tgs = [se.ten_god_idx(dm_s, se.BRANCH_MAIN_STEM[p[1]]) for p in pillars]
    all_tg = set(tgs + b_tgs)

    # Monthly hidden stems 투간 check
    m_hidden = {hs for hs, _ in se.BRANCH_HIDDEN_STEMS[c.month[1]]}
    tugan = 1.0 if any(s in m_hidden for s in surface_stems) else 0.0

    # Ten God indices: 0=비견, 1=겁재, 2=식신, 3=상관, 4=편재, 5=정재, 6=편관, 7=정관, 8=편인, 9=정인
    f = {
        "gk_type": nf["gyeokguk_tg"],
        "gk_tugan": tugan,
        # 파격 (Pattern breakers)
        "gk_sanggwan_gyeongwan": 1.0 if (3 in all_tg and 7 in all_tg and 9 not in all_tg) else 0.0,
        "gk_hyosin_talsik": 1.0 if (8 in all_tg and 2 in all_tg and 4 not in all_tg) else 0.0,
        "gk_gungeop_jaengjae": 1.0 if ((nf["tgg_0"] > 0.35) and (4 in all_tg or 5 in all_tg) and nf["tgg_1"] < 0.10) else 0.0,
        "gk_gwansal_honjap": 1.0 if (6 in all_tg and 7 in all_tg) else 0.0,
        "gk_jae_geuk_in": 1.0 if ((4 in all_tg or 5 in all_tg) and (8 in all_tg or 9 in all_tg) and 7 not in all_tg) else 0.0,
        # 성격 (Pattern completers)
        "gk_siksin_jesal": 1.0 if (2 in all_tg and 6 in all_tg) else 0.0,
        "gk_salin_sangsaeng": 1.0 if (6 in all_tg and (8 in all_tg or 9 in all_tg)) else 0.0,
        "gk_gwanin_sangsaeng": 1.0 if (7 in all_tg and 9 in all_tg) else 0.0,
        "gk_sanggwan_paein": 1.0 if (3 in all_tg and 9 in all_tg) else 0.0,
        "gk_siksin_saengjae": 1.0 if ((2 in all_tg or 3 in all_tg) and (4 in all_tg or 5 in all_tg)) else 0.0,
    }
    f["gk_net_quality"] = (
        f["gk_tugan"] + f["gk_siksin_jesal"] + f["gk_salin_sangsaeng"] + f["gk_gwanin_sangsaeng"]
        + f["gk_sanggwan_paein"] + f["gk_siksin_saengjae"]
        - f["gk_sanggwan_gyeongwan"] - f["gk_hyosin_talsik"] - f["gk_gungeop_jaengjae"]
        - f["gk_gwansal_honjap"] - f["gk_jae_geuk_in"]
    )
    return f

GANYEO_JIDONG = {(0, 2), (1, 3), (2, 6), (3, 5), (4, 4), (4, 10), (5, 1), (5, 7), (6, 8), (7, 9), (8, 0), (9, 11)}

HONGYEOM_MAP = {0: 6, 1: 6, 2: 2, 3: 7, 4: 4, 5: 4, 6: 10, 7: 9, 8: 0, 9: 8}

HYEONCHIM_STEMS = {0, 7}

HYEONCHIM_BRANCHES = {3, 6, 8}

def extract_special_features(c: se.SajuChart, nf: Dict[str, float]) -> Dict[str, float]:
    pillars = [c.year, c.month, c.day] + ([c.hour] if c.hour else [])
    stems = [p[0] for p in pillars]
    branches = [p[1] for p in pillars]
    dm_s = c.day[0]
    bset = set(branches)
    sset = set(stems)

    gk = extract_gyeokguk_school_features(c, nf)

    # 삼기귀인 (Three Wonders: 천상 갑무경, 지하 을병정, 인중 신임계 in adjacent/chart stems)
    has_samgi = 1.0 if ({0, 4, 6}.issubset(sset) or {1, 2, 3}.issubset(sset) or {7, 8, 9}.issubset(sset)) else 0.0
    # 간여지동 (Day Pillar stem & branch same element)
    is_ganyeo = 1.0 if c.day in GANYEO_JIDONG else 0.0
    # 홍염살 (charm/passion star by Day Master)
    has_hongyeom = 1.0 if HONGYEOM_MAP[dm_s] in bset else 0.0
    # 현침살 (sharp needle star: medical/surgical/military/writing; count >= 2)
    hyeon_cnt = sum(1 for s in stems if s in HYEONCHIM_STEMS) + sum(1 for b in branches if b in HYEONCHIM_BRANCHES)
    has_hyeonchim = 1.0 if hyeon_cnt >= 2 else 0.0
    # 천라지망 (술+해 or 진+사 in natal branches)
    has_cheolla = 1.0 if ({10, 11}.issubset(bset) or {4, 5}.issubset(bset)) else 0.0
    # 종격 / 극편중 (extreme Day Master strength: very strong > 0.72 or very weak < 0.16)
    is_extreme_jong = 1.0 if (nf["dm_strength"] >= 0.72 or nf["dm_strength"] <= 0.16) else 0.0
    # 귀격 종합 (성격 조합 중 하나 이상 + 투간)
    has_gwigyeok = 1.0 if (gk["gk_net_quality"] >= 2.0) else 0.0

    return {
        "has_cheoneul": nf["has_cheoneul"],
        "has_samgi": has_samgi,
        "has_dohwa": nf["has_dohwa"],
        "has_yeokma": nf["has_yeokma"],
        "has_hwagae": nf["has_hwagae"],
        "is_gwoegang": nf["is_gwoegang"],
        "is_baekho": nf["is_baekho"],
        "has_yangin": nf["has_yangin"],
        "is_ganyeo_jidong": is_ganyeo,
        "has_hongyeom": has_hongyeom,
        "has_hyeonchim": has_hyeonchim,
        "has_cheolla_jimang": has_cheolla,
        "is_extreme_jong": is_extreme_jong,
        "gk_tugan": gk["gk_tugan"],
        "gk_net_quality": gk["gk_net_quality"],
        "has_gwigyeok": has_gwigyeok,
        "elem_entropy": nf["elem_entropy"],
        "elem_missing_cnt": nf["elem_missing_cnt"],
    }
