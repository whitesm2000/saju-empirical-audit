"""
Deterministic Astronomical Manse-ryeok (만세력) & Saju (사주명리학) Engine.

Computes exact Four Pillars (연·월·일·시주), Ten Gods (십성), Five Elements (오행),
Hidden Stems (지장간), Day Master strength (억부 신강/신약), Climate balance (조후),
Monthly Pattern (격국), 12 Life Stages (12운성), Major Shensha (신살),
Luck Pillars (대운) with exact astronomical onset age, and Annual/Decadal interactions
(충·합·형·파·해·천극지충·삼재·공망).

Astronomical basis:
- Uses `ephem` (VSOP87 / ELP2000-82) to compute true apparent solar ecliptic longitude
  for exact solar terms (절기) and exact apparent local solar time (진태양시) from JD_UT + longitude.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import ephem

# ---------------------------------------------------------------------------
# Fundamental constants
# ---------------------------------------------------------------------------

STEMS = ["갑", "을", "병", "정", "무", "기", "경", "신", "임", "계"]
STEMS_HANJA = ["甲", "乙", "丙", "丁", "戊", "己", "庚", "辛", "壬", "癸"]
BRANCHES = ["자", "축", "인", "묘", "진", "사", "오", "미", "신", "유", "술", "해"]
BRANCHES_HANJA = ["子", "丑", "寅", "卯", "辰", "巳", "午", "未", "申", "酉", "戌", "亥"]

# Five Elements: 0=Wood(목), 1=Fire(화), 2=Earth(토), 3=Metal(금), 4=Water(수)
ELEMENTS = ["wood", "fire", "earth", "metal", "water"]
STEM_ELEM = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
STEM_YINYANG = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0]  # 1=Yang, 0=Yin

# Branch main element (체/정기): 자수, 축토, 인목, 묘목, 진토, 사화, 오화, 미토, 신금, 유금, 술토, 해수
BRANCH_ELEM = [4, 2, 0, 0, 2, 1, 1, 2, 3, 3, 2, 4]
BRANCH_MAIN_STEM = [9, 5, 0, 1, 4, 2, 3, 5, 6, 7, 4, 8]  # 정기 (for 십성)

# Hidden Stems (지장간): list of (stem_idx, weight) summing to 1.0
BRANCH_HIDDEN_STEMS: List[List[Tuple[int, float]]] = [
    [(8, 0.33), (9, 0.67)],              # 자: 임(10), 계(20)
    [(9, 0.30), (7, 0.10), (5, 0.60)],   # 축: 계(9), 신(3), 기(18)
    [(4, 0.23), (2, 0.23), (0, 0.54)],   # 인: 무(7), 병(7), 갑(16)
    [(0, 0.33), (1, 0.67)],              # 묘: 갑(10), 을(20)
    [(1, 0.30), (9, 0.10), (4, 0.60)],   # 진: 을(9), 계(3), 무(18)
    [(4, 0.23), (6, 0.23), (2, 0.54)],   # 사: 무(7), 경(7), 병(16)
    [(2, 0.33), (5, 0.33), (3, 0.34)],   # 오: 병(10), 기(10), 정(10)
    [(3, 0.30), (1, 0.10), (5, 0.60)],   # 미: 정(9), 을(3), 기(18)
    [(4, 0.23), (8, 0.23), (6, 0.54)],   # 신: 무(7), 임(7), 경(16)
    [(6, 0.33), (7, 0.67)],              # 유: 경(10), 신(20)
    [(7, 0.30), (3, 0.10), (4, 0.60)],   # 술: 신(9), 정(3), 무(18)
    [(4, 0.23), (0, 0.23), (8, 0.54)],   # 해: 무(7), 갑(7), 임(16)
]

# Ten Gods (십성) names indexed by (relation_to_day_master, same_polarity)
# Element diff = (target_elem - dm_elem) % 5:
# 0: same (비겁), 1: DM generates (식상), 2: DM controls (재성), 3: controls DM (관성), 4: generates DM (인성)
TEN_GODS = [
    "비견", "겁재",   # 0: same elem (same polarity, diff polarity)
    "식신", "상관",   # 1: output
    "편재", "정재",   # 2: wealth
    "편관", "정관",   # 3: officer/authority
    "편인", "정인",   # 4: resource
]
TEN_GOD_GROUPS = ["비겁", "식상", "재성", "관성", "인성"]

# 12 Life Stages (12운성): 장생=0 ... 양=11
STAGES_12 = ["장생", "목욕", "관대", "건록", "제왕", "쇠", "병", "사", "묘", "절", "태", "양"]
# Starting branch (장생지) for each Day Stem (standard 양순음역 자평법):
# 갑:해(11), 을:오(6), 병:인(2), 정:유(9), 무:인(2), 기:유(9), 경:사(5), 신:자(0), 임:신(8), 계:묘(3)
STAGE12_START = [11, 6, 2, 9, 2, 9, 5, 0, 8, 3]

# Branch interactions
BRANCH_CLASH = {0: 6, 6: 0, 1: 7, 7: 1, 2: 8, 8: 2, 3: 9, 9: 3, 4: 10, 10: 4, 5: 11, 11: 5}
BRANCH_SIX_COMBINE = {0: 1, 1: 0, 2: 11, 11: 2, 3: 10, 10: 3, 4: 9, 9: 4, 5: 8, 8: 5, 6: 7, 7: 6}
BRANCH_HARM = {0: 7, 7: 0, 1: 6, 6: 1, 2: 5, 5: 2, 3: 4, 4: 3, 8: 11, 11: 8, 9: 10, 10: 9}
BRANCH_DESTRUCTION = {0: 9, 9: 0, 1: 4, 4: 1, 2: 11, 11: 2, 3: 6, 6: 3, 5: 8, 8: 5, 7: 10, 10: 7}
BRANCH_WONJIN = {0: 7, 7: 0, 1: 6, 6: 1, 2: 9, 9: 2, 3: 8, 8: 3, 4: 11, 11: 4, 5: 10, 10: 5}

# Triads (삼합): {frozenset: element}
TRIADS = [
    ({8, 0, 4}, 4),   # 신자진 수
    ({11, 3, 7}, 0),  # 해묘미 목
    ({2, 6, 10}, 1),  # 인오술 화
    ({5, 9, 1}, 3),   # 사유축 금
]
# Punishment pairs/groups (형)
PUNISHMENT_PAIRS = {
    (2, 5), (5, 2), (5, 8), (8, 5), (2, 8), (8, 2),  # 인사신 삼형
    (1, 10), (10, 1), (10, 7), (7, 10), (1, 7), (7, 1),  # 축술미 삼형
    (0, 3), (3, 0),  # 자묘형
    (4, 4), (6, 6), (9, 9), (11, 11),  # 자형 (진진, 오오, 유유, 해해)
}

# Stem combinations & clashes
STEM_COMBINE = {0: 5, 5: 0, 1: 6, 6: 1, 2: 7, 7: 2, 3: 8, 8: 3, 4: 9, 9: 4}
STEM_CLASH = {0: 6, 6: 0, 1: 7, 7: 1, 2: 8, 8: 2, 3: 9, 9: 3}

# Samjae (삼재): birth year branch -> set of 3 calamity year branches
SAMJAE_MAP = {
    8: {2, 3, 4}, 0: {2, 3, 4}, 4: {2, 3, 4},     # 신자진 -> 인묘진
    2: {8, 9, 10}, 6: {8, 9, 10}, 10: {8, 9, 10}, # 인오술 -> 신유술
    5: {11, 0, 1}, 9: {11, 0, 1}, 1: {11, 0, 1},  # 사유축 -> 해자축
    11: {5, 6, 7}, 3: {5, 6, 7}, 7: {5, 6, 7},    # 해묘미 -> 사오미
}

# Shensha lookup by triad group of reference branch (year or day branch)
DOHWA_MAP = {8: 9, 0: 9, 4: 9, 2: 3, 6: 3, 10: 3, 5: 6, 9: 6, 1: 6, 11: 0, 3: 0, 7: 0}
YEOKMA_MAP = {8: 2, 0: 2, 4: 2, 2: 8, 6: 8, 10: 8, 5: 11, 9: 11, 1: 11, 11: 5, 3: 5, 7: 5}
HWAGAE_MAP = {8: 4, 0: 4, 4: 4, 2: 10, 6: 10, 10: 10, 5: 1, 9: 1, 1: 1, 11: 7, 3: 7, 7: 7}
CHEONEUL_MAP = {
    0: {1, 7}, 4: {1, 7}, 6: {1, 7},
    1: {0, 8}, 5: {0, 8},
    2: {11, 9}, 3: {11, 9},
    7: {6, 2},
    8: {3, 5}, 9: {3, 5},
}
YANGIN_MAP = {0: 3, 2: 6, 4: 6, 6: 9, 8: 0}  # Yang Day Masters only (standard)
GWOEGANG_PILLARS = {(6, 4), (6, 10), (8, 4), (8, 10), (4, 10)}  # 경진, 경술, 임진, 임술, 무술
BAEKHO_PILLARS = {(0, 4), (1, 7), (2, 10), (3, 1), (4, 4), (8, 10), (9, 1)}  # 갑진, 을미, 병술, 정축, 무진, 임술, 계축
GWIMUN_PAIRS = {(0, 9), (9, 0), (1, 6), (6, 1), (2, 7), (7, 2), (3, 8), (8, 3), (4, 11), (11, 4), (5, 10), (10, 5)}

# Ephem Julian Day epoch offset: ephem.Date(0) == 1899-12-31 12:00:00 UT == JD 2415020.0
EPHEM_JD_OFFSET = 2415020.0


# ---------------------------------------------------------------------------
# Astronomical Helpers (Exact Solar Longitude & True Solar Time)
# ---------------------------------------------------------------------------

def jd_to_ephem(jd_ut: float) -> ephem.Date:
    return ephem.Date(jd_ut - EPHEM_JD_OFFSET)


def solar_longitude_deg(jd_ut: float) -> float:
    """True apparent geocentric ecliptic longitude of the Sun in [0, 360) degrees."""
    d = jd_to_ephem(jd_ut)
    sun = ephem.Sun(d)
    eq = ephem.Equatorial(sun.ra, sun.dec, epoch=d)
    ecl = ephem.Ecliptic(eq, epoch=d)
    return math.degrees(float(ecl.lon)) % 360.0


def find_solar_term_jd(approx_jd: float, target_lon_deg: float) -> float:
    """Newton-Raphson search for exact JD_UT when Sun reaches target_lon_deg (<1 sec precision)."""
    jd = approx_jd
    for _ in range(8):
        lon = solar_longitude_deg(jd)
        diff = (target_lon_deg - lon + 180.0) % 360.0 - 180.0
        if abs(diff) < 1e-6:  # ~0.08 seconds
            break
        jd += diff / 0.9856474  # mean solar motion deg/day
    return jd


def equation_of_time_minutes(jd_ut: float) -> float:
    """
    Equation of Time in minutes: Apparent Solar Time - Mean Solar Time.
    Computed directly from ephem Sun right ascension vs Greenwich Mean Sidereal Time.
    """
    d = jd_to_ephem(jd_ut)
    obs = ephem.Observer()
    obs.date = d
    obs.lon = "0"
    obs.lat = "0"
    sun = ephem.Sun(obs)
    # Apparent solar hour angle at Greenwich (radians): LST(0) - RA
    ha_rad = float(obs.sidereal_time()) - float(sun.ra)
    # Apparent solar time at Greenwich in hours: (ha_hours + 12) % 24
    ast_greenwich_h = (math.degrees(ha_rad) / 15.0 + 12.0) % 24.0
    # Mean solar time at Greenwich (UT) in hours:
    ut_h = ((jd_ut + 0.5) % 1.0) * 24.0
    diff_h = (ast_greenwich_h - ut_h + 12.0) % 24.0 - 12.0
    return diff_h * 60.0


def apparent_solar_jd(jd_ut: float, lon_deg: float, use_true_solar: bool = True) -> float:
    """
    Returns a pseudo-JD whose fractional part (+0.5) gives local solar time of day
    and whose integer floor(jd + 0.5) gives the local solar Gregorian day number.
    """
    lmt_jd = jd_ut + lon_deg / 360.0
    if not use_true_solar:
        return lmt_jd
    eot_days = equation_of_time_minutes(jd_ut) / 1440.0
    return lmt_jd + eot_days


def gregorian_to_jd_ut(year: int, month: int, day: int, hour: float = 12.0) -> float:
    """Convert Gregorian calendar date/time (UT) to Julian Day Number."""
    a = (14 - month) // 12
    y = year + 4800 - a
    m = month + 12 * a - 3
    jdn = day + (153 * m + 2) // 5 + 365 * y + y // 4 - y // 100 + y // 400 - 32045
    return jdn - 0.5 + hour / 24.0


# ---------------------------------------------------------------------------
# Core Saju Calculations
# ---------------------------------------------------------------------------

def sexagenary_index(stem: int, branch: int) -> int:
    """Return 0..59 index for valid (stem, branch) pair."""
    # Solve idx % 10 == stem and idx % 12 == branch
    return (6 * stem - 5 * branch) % 60


def index_to_pillar(idx: int) -> Tuple[int, int]:
    idx %= 60
    return (idx % 10, idx % 12)


def pillar_str(stem: int, branch: int) -> str:
    return STEMS[stem] + BRANCHES[branch]


def ten_god_idx(dm_stem: int, target_stem: int) -> int:
    """Return 0..9 Ten God index of target_stem relative to Day Master dm_stem."""
    ediff = (STEM_ELEM[target_stem] - STEM_ELEM[dm_stem]) % 5
    diff_pol = 0 if STEM_YINYANG[target_stem] == STEM_YINYANG[dm_stem] else 1
    return ediff * 2 + diff_pol


def stage_12_idx(dm_stem: int, branch: int) -> int:
    """Return 0..11 Twelve Life Stage index (장생..양) of Day Master at branch."""
    start = STAGE12_START[dm_stem]
    if STEM_YINYANG[dm_stem] == 1:
        return (branch - start) % 12
    else:
        return (start - branch) % 12


def gongmang_branches(stem: int, branch: int) -> Tuple[int, int]:
    """Return the two empty (공망) branches for a given pillar."""
    # In the 10-day decade (순), the stem offset from 갑(0) is `stem`.
    # The decade starts at (0, (branch - stem) % 12); empty branches are 10 and 11 steps later.
    start_b = (branch - stem) % 12
    return ((start_b + 10) % 12, (start_b + 11) % 12)


def day_pillar_from_jdn(jdn: int) -> Tuple[int, int]:
    """
    Exact 60-day sexagenary cycle from integer Julian Day Number (floor(local_jd + 0.5)).
    Verified anchor: 1900-01-01 (Gregorian) has JDN = 2415021 and is 갑술 (stem=0, branch=10, idx=10).
    Check: (2415021 + 49) % 60 = 2415070 % 60 = 10 -> 갑술!
    Check: 2000-01-01 has JDN = 2451545 -> (2451545 + 49) % 60 = 54 -> 무오 (stem=4, branch=6)!
    """
    idx = (jdn + 49) % 60
    return (idx % 10, idx % 12)


@dataclass
class SajuChart:
    # Pillars: (stem_idx, branch_idx)
    year: Tuple[int, int]
    month: Tuple[int, int]
    day: Tuple[int, int]
    hour: Optional[Tuple[int, int]]  # None for 6-pillar (삼주) mode
    gender: Optional[str]            # 'M' or 'F'
    # Astronomical metadata
    solar_lon_deg: float
    min_to_nearest_jieqi: float      # minutes to nearest 절기 boundary (for sensitivity filtering)
    min_to_midnight_or_23h: Optional[float]  # minutes to 23:00/00:00 boundary
    # Daewun (if gender known)
    daeun_forward: Optional[bool]
    daeun_start_age: Optional[float]  # exact continuous onset age in years
    daeun_pillars: List[Tuple[int, int]]  # 10 decadal pillars (covering ~100 yrs)


def compute_saju_from_jd(
    jd_ut: float,
    lon_deg: float = 0.0,
    gender: Optional[str] = None,
    has_time: bool = True,
    use_true_solar: bool = True,
    ja_mode: str = "classic",  # "classic": day rolls at 23:00; "midnight": day rolls at 00:00 (야자시)
    southern_hemisphere_flip: bool = False,
    lat_deg: float = 0.0,
) -> SajuChart:
    """
    Compute exact Saju chart from Julian Day UT + geographic longitude.
    For 6-pillar mode (has_time=False), pass noon local time JD_UT; hour pillar is None.
    """
    sol_lon = solar_longitude_deg(jd_ut)
    if southern_hemisphere_flip and lat_deg < 0:
        eff_lon = (sol_lon + 180.0) % 360.0
    else:
        eff_lon = sol_lon

    # 1. Exact Solar Year (changes at 입춘, eff_lon == 315 deg)
    # Approximate Gregorian year from JD_UT
    d_tuple = ephem.Date(jd_ut - EPHEM_JD_OFFSET).tuple()
    greg_year = d_tuple[0]
    # Find Lichun (315 deg) around Feb 4 of greg_year
    lichun_approx = gregorian_to_jd_ut(greg_year, 2, 4, 12.0)
    lichun_jd = find_solar_term_jd(lichun_approx, 315.0)
    saju_year = greg_year if jd_ut >= lichun_jd else greg_year - 1
    # Year pillar: 1984 = 갑자 (idx 0) -> (saju_year - 4) % 60
    y_idx = (saju_year - 4) % 60
    year_pillar = index_to_pillar(y_idx)

    # 2. Exact Solar Month (changes at 315, 345, 15, 45, ..., 285 deg)
    # Offset from 315 deg in 30-deg steps -> 0=인월(2), 1=묘월(3), ..., 11=축월(1)
    m_offset = int(((eff_lon - 315.0) % 360.0) // 30.0)
    m_branch = (m_offset + 2) % 12
    # 오호둔법: 인월 stem = ((y_stem % 5) * 2 + 2) % 10
    m_stem = ((year_pillar[0] % 5) * 2 + 2 + m_offset) % 10
    month_pillar = (m_stem, m_branch)

    # Nearest 절기 (315 + 30*k) distance in minutes (for boundary sensitivity filtering & 대운)
    prev_jieqi_lon = (315.0 + 30.0 * m_offset) % 360.0
    next_jieqi_lon = (315.0 + 30.0 * (m_offset + 1)) % 360.0
    deg_since_prev = (eff_lon - prev_jieqi_lon) % 360.0
    deg_to_next = (next_jieqi_lon - eff_lon) % 360.0
    prev_jieqi_jd = find_solar_term_jd(jd_ut - deg_since_prev / 0.9856, prev_jieqi_lon)
    next_jieqi_jd = find_solar_term_jd(jd_ut + deg_to_next / 0.9856, next_jieqi_lon)
    min_to_jieqi = min(abs(jd_ut - prev_jieqi_jd), abs(next_jieqi_jd - jd_ut)) * 1440.0

    # 3. Day & Hour Pillars using local solar time
    local_jd = apparent_solar_jd(jd_ut, lon_deg, use_true_solar=use_true_solar)
    jdn = math.floor(local_jd + 0.5)
    local_hour = ((local_jd + 0.5) - jdn) * 24.0  # in [0, 24)

    if not has_time:
        day_pillar = day_pillar_from_jdn(jdn)
        hour_pillar = None
        min_to_ja = None
    else:
        # Distance in minutes to 23:00 or 00:00 boundary (sensitivity check)
        d_to_23 = min(abs(local_hour - 23.0), abs(local_hour + 1.0)) * 60.0
        d_to_00 = min(local_hour, 24.0 - local_hour) * 60.0
        min_to_ja = min(d_to_23, d_to_00)

        if ja_mode == "classic":
            # Day changes at 23:00 (자시 시작)
            eff_jdn = jdn + 1 if local_hour >= 23.0 else jdn
            day_pillar = day_pillar_from_jdn(eff_jdn)
            h_branch = int(((local_hour + 1.0) % 24.0) // 2.0)
            h_stem = ((day_pillar[0] % 5) * 2 + h_branch) % 10
            hour_pillar = (h_stem, h_branch)
        else:
            # 야자시 (midnight split): day changes at 00:00; 23:00-24:00 uses current day's pillar,
            # next day's 자시 stem (traditional 야자시)
            day_pillar = day_pillar_from_jdn(jdn)
            h_branch = int(((local_hour + 1.0) % 24.0) // 2.0)
            stem_base_day = day_pillar_from_jdn(jdn + 1)[0] if local_hour >= 23.0 else day_pillar[0]
            h_stem = ((stem_base_day % 5) * 2 + h_branch) % 10
            hour_pillar = (h_stem, h_branch)

    # 4. Daewun (대운)
    daeun_forward = None
    daeun_start_age = None
    daeun_pillars: List[Tuple[int, int]] = []
    if gender in ("M", "F"):
        y_yang = STEM_YINYANG[year_pillar[0]] == 1
        daeun_forward = (y_yang and gender == "M") or ((not y_yang) and gender == "F")
        days_to_term = (next_jieqi_jd - jd_ut) if daeun_forward else (jd_ut - prev_jieqi_jd)
        daeun_start_age = max(0.0, days_to_term / 3.0)
        m_idx = sexagenary_index(*month_pillar)
        step = 1 if daeun_forward else -1
        for k in range(1, 12):
            daeun_pillars.append(index_to_pillar(m_idx + step * k))

    return SajuChart(
        year=year_pillar,
        month=month_pillar,
        day=day_pillar,
        hour=hour_pillar,
        gender=gender,
        solar_lon_deg=sol_lon,
        min_to_nearest_jieqi=min_to_jieqi,
        min_to_midnight_or_23h=min_to_ja,
        daeun_forward=daeun_forward,
        daeun_start_age=daeun_start_age,
        daeun_pillars=daeun_pillars,
    )


def year_pillar_for_calendar_year(cal_year: int) -> Tuple[int, int]:
    """Return the 세운 (Annual Pillar) for a solar year (from 입춘 of cal_year)."""
    return index_to_pillar((cal_year - 4) % 60)


def active_daeun_at_age(chart: SajuChart, age: float) -> Optional[Tuple[int, int]]:
    """Return active 10-year 대운 pillar at a given continuous age (or month pillar before onset)."""
    if chart.daeun_start_age is None or not chart.daeun_pillars:
        return None
    if age < chart.daeun_start_age:
        return chart.month  # 소운/월주 이전 구간
    idx = int((age - chart.daeun_start_age) // 10.0)
    if 0 <= idx < len(chart.daeun_pillars):
        return chart.daeun_pillars[idx]
    return chart.daeun_pillars[-1]


# ---------------------------------------------------------------------------
# Derived Classical Saju Features (억부, 격국, 조후, 십성, 신살, 12운성)
# ---------------------------------------------------------------------------

def extract_natal_features(chart: SajuChart) -> Dict[str, float]:
    """
    Extract comprehensive classical Saju features for statistical & ML analysis.
    Works seamlessly for both 8-pillar (with hour) and 6-pillar (hour=None) charts.
    """
    dm_s, dm_b = chart.day
    dm_elem = STEM_ELEM[dm_s]
    pillars = [chart.year, chart.month, chart.day]
    if chart.hour is not None:
        pillars.append(chart.hour)

    feats: Dict[str, float] = {}

    # Raw indices (for model-free ML ceiling)
    feats["y_stem"] = chart.year[0]
    feats["y_branch"] = chart.year[1]
    feats["m_stem"] = chart.month[0]
    feats["m_branch"] = chart.month[1]
    feats["d_stem"] = chart.day[0]
    feats["d_branch"] = chart.day[1]
    feats["d_pillar60"] = sexagenary_index(*chart.day)
    if chart.hour is not None:
        feats["h_stem"] = chart.hour[0]
        feats["h_branch"] = chart.hour[1]
        feats["h_pillar60"] = sexagenary_index(*chart.hour)

    # 1. Five Elements weighted counts (surface stems + hidden stems in branches, 월지 weighted 2x)
    elem_counts = [0.0] * 5
    tengod_counts = [0.0] * 10
    tengod_group_counts = [0.0] * 5
    yin_count = 0.0
    yang_count = 0.0

    for i, (s, b) in enumerate(pillars):
        w_s = 1.0
        w_b = 2.0 if i == 1 else 1.0  # 월지 carries double weight in 자평명리
        elem_counts[STEM_ELEM[s]] += w_s
        if STEM_YINYANG[s] == 1:
            yang_count += 1
        else:
            yin_count += 1
        if i != 2:  # exclude Day Master itself from Ten God counts
            tg = ten_god_idx(dm_s, s)
            tengod_counts[tg] += w_s
            tengod_group_counts[tg // 2] += w_s
        # Branch main stem & hidden stems
        for hs, hw in BRANCH_HIDDEN_STEMS[b]:
            elem_counts[STEM_ELEM[hs]] += w_b * hw
            tg_h = ten_god_idx(dm_s, hs)
            tengod_counts[tg_h] += w_b * hw
            tengod_group_counts[tg_h // 2] += w_b * hw
        if STEM_YINYANG[BRANCH_MAIN_STEM[b]] == 1:
            yang_count += 1
        else:
            yin_count += 1

    total_w = sum(elem_counts)
    for e_i, e_name in enumerate(ELEMENTS):
        feats[f"elem_{e_name}"] = elem_counts[e_i] / total_w
    feats["elem_entropy"] = -sum((c / total_w) * math.log((c / total_w) + 1e-12) for c in elem_counts)
    feats["elem_max_share"] = max(elem_counts) / total_w
    feats["elem_missing_cnt"] = sum(1 for c in elem_counts if c < 0.05)
    feats["yang_ratio"] = yang_count / (yang_count + yin_count)

    tg_total = sum(tengod_counts) + 1e-12
    for i, name in enumerate(TEN_GODS):
        feats[f"tg_{i}"] = tengod_counts[i] / tg_total
    for i, gname in enumerate(TEN_GOD_GROUPS):
        feats[f"tgg_{i}"] = tengod_group_counts[i] / tg_total

    # 2. Day Master Strength (억부론: 신강/신약 score)
    # Support = 비겁 (group 0) + 인성 (group 4)
    support_ratio = (tengod_group_counts[0] + tengod_group_counts[4]) / tg_total
    m_main_tg_grp = ten_god_idx(dm_s, BRANCH_MAIN_STEM[chart.month[1]]) // 2
    d_main_tg_grp = ten_god_idx(dm_s, BRANCH_MAIN_STEM[chart.day[1]]) // 2
    deuk_ryeong = 1.0 if m_main_tg_grp in (0, 4) else 0.0
    deuk_ji = 1.0 if d_main_tg_grp in (0, 4) else 0.0
    strength_score = 0.50 * support_ratio + 0.35 * deuk_ryeong + 0.15 * deuk_ji
    feats["dm_strength"] = strength_score
    feats["is_singang"] = 1.0 if strength_score >= 0.48 else 0.0

    # 억부 용신 element (primary useful element)
    # If 신강: prefer 관성((dm+3)%5) / 식상((dm+1)%5) / 재성((dm+2)%5); simple standard:
    # if 인성 heavy -> 재성; if 비겁 heavy -> 관성; else 식상
    if strength_score >= 0.48:
        if tengod_group_counts[4] > tengod_group_counts[0]:
            yongsin_elem = (dm_elem + 2) % 5  # 재성
        elif tengod_group_counts[0] > 0.28 * tg_total:
            yongsin_elem = (dm_elem + 3) % 5  # 관성
        else:
            yongsin_elem = (dm_elem + 1) % 5  # 식상
    else:
        # 신약: prefer 인성((dm+4)%5) or 비겁(dm)
        yongsin_elem = (dm_elem + 4) % 5 if tengod_group_counts[3] >= tengod_group_counts[2] else dm_elem
    feats["yongsin_elem"] = yongsin_elem

    # 3. 조후 (Climate / Seasonal balance)
    mb = chart.month[1]
    feats["is_winter_birth"] = 1.0 if mb in (11, 0, 1) else 0.0
    feats["is_summer_birth"] = 1.0 if mb in (5, 6, 7) else 0.0
    # Climate score: winter with fire (elem 1), summer with water (elem 4)
    if mb in (11, 0, 1):
        feats["johu_met"] = 1.0 if elem_counts[1] >= 1.0 else 0.0
    elif mb in (5, 6, 7):
        feats["johu_met"] = 1.0 if elem_counts[4] >= 1.0 else 0.0
    else:
        feats["johu_met"] = 1.0

    # 4. 격국 (Monthly Branch Main Ten God: 0..9)
    feats["gyeokguk_tg"] = ten_god_idx(dm_s, BRANCH_MAIN_STEM[chart.month[1]])

    # 5. 12운성 at Day Branch (일지 자좌) and Month Branch (월지)
    feats["stage12_day"] = stage_12_idx(dm_s, chart.day[1])
    feats["stage12_month"] = stage_12_idx(dm_s, chart.month[1])

    # 6. Natal Interactions (원국 합/충/형/원진)
    branches = [p[1] for p in pillars]
    stems = [p[0] for p in pillars]
    n_clash = 0
    n_combine = 0
    n_punish = 0
    n_harm = 0
    n_gwimun = 0
    for i in range(len(branches)):
        for j in range(i + 1, len(branches)):
            b1, b2 = branches[i], branches[j]
            if BRANCH_CLASH.get(b1) == b2:
                n_clash += 1
            if BRANCH_SIX_COMBINE.get(b1) == b2:
                n_combine += 1
            if (b1, b2) in PUNISHMENT_PAIRS:
                n_punish += 1
            if BRANCH_HARM.get(b1) == b2:
                n_harm += 1
            if (b1, b2) in GWIMUN_PAIRS:
                n_gwimun += 1
    feats["natal_branch_clash"] = n_clash
    feats["natal_branch_combine"] = n_combine
    feats["natal_branch_punish"] = n_punish
    feats["natal_branch_harm"] = n_harm
    feats["natal_gwimun"] = n_gwimun
    # Spouse palace (일지) clash in natal chart (classic divorce/marital instability indicator!)
    feats["natal_day_branch_clash"] = 1.0 if any(
        BRANCH_CLASH.get(chart.day[1]) == branches[i] for i in range(len(branches)) if i != 2
    ) else 0.0
    feats["natal_day_branch_combine"] = 1.0 if any(
        BRANCH_SIX_COMBINE.get(chart.day[1]) == branches[i] for i in range(len(branches)) if i != 2
    ) else 0.0

    # 7. Major Shensha (신살)
    yb, db = chart.year[1], chart.day[1]
    other_b_set = set(branches)
    feats["has_dohwa"] = 1.0 if (DOHWA_MAP[yb] in other_b_set or DOHWA_MAP[db] in other_b_set) else 0.0
    feats["has_yeokma"] = 1.0 if (YEOKMA_MAP[yb] in other_b_set or YEOKMA_MAP[db] in other_b_set) else 0.0
    feats["has_hwagae"] = 1.0 if (HWAGAE_MAP[yb] in other_b_set or HWAGAE_MAP[db] in other_b_set) else 0.0
    feats["has_cheoneul"] = 1.0 if any(b in CHEONEUL_MAP[dm_s] for b in branches) else 0.0
    feats["has_yangin"] = 1.0 if (dm_s in YANGIN_MAP and YANGIN_MAP[dm_s] in other_b_set) else 0.0
    feats["is_gwoegang"] = 1.0 if chart.day in GWOEGANG_PILLARS else 0.0
    feats["is_baekho"] = 1.0 if any(p in BAEKHO_PILLARS for p in pillars) else 0.0
    gm = set(gongmang_branches(*chart.day))
    feats["has_gongmang"] = 1.0 if any(branches[i] in gm for i in range(len(branches)) if i != 2) else 0.0

    return feats


# ---------------------------------------------------------------------------
# Annual (세운) & Decadal (대운) Timing Interaction Features
# ---------------------------------------------------------------------------

def extract_year_timing_features(
    chart: SajuChart,
    natal_feats: Dict[str, float],
    event_cal_year: int,
    age_at_event: Optional[float] = None,
) -> Dict[str, float]:
    """
    Compute pre-registered classical Saju timing interactions between a natal chart
    and a specific calendar year's 세운 (and active 대운 if gender+age available).
    """
    se_s, se_b = year_pillar_for_calendar_year(event_cal_year)
    dm_s, dm_b = chart.day
    yb = chart.year[1]
    mb = chart.month[1]
    ys, ms = chart.year[0], chart.month[0]
    pillars = [chart.year, chart.month, chart.day] + ([chart.hour] if chart.hour else [])
    branches = [p[1] for p in pillars]
    yongsin_elem = int(natal_feats["yongsin_elem"])
    is_singang = natal_feats["is_singang"] > 0.5

    f: Dict[str, float] = {}

    # 1. Core branch clashes / combines / punishments with 세운
    f["se_clash_day_branch"] = 1.0 if BRANCH_CLASH.get(dm_b) == se_b else 0.0
    f["se_combine_day_branch"] = 1.0 if BRANCH_SIX_COMBINE.get(dm_b) == se_b else 0.0
    f["se_clash_month_branch"] = 1.0 if BRANCH_CLASH.get(mb) == se_b else 0.0
    f["se_clash_year_branch"] = 1.0 if BRANCH_CLASH.get(yb) == se_b else 0.0
    f["se_clash_any"] = 1.0 if any(BRANCH_CLASH.get(b) == se_b for b in branches) else 0.0
    f["se_punish_any"] = 1.0 if any((b, se_b) in PUNISHMENT_PAIRS for b in branches) else 0.0
    f["se_punish_day"] = 1.0 if (dm_b, se_b) in PUNISHMENT_PAIRS else 0.0
    f["se_harm_day"] = 1.0 if BRANCH_HARM.get(dm_b) == se_b else 0.0

    # 천극지충 (Stem clash + Branch clash with Day or Month or Year Pillar)
    f["se_cheonguk_jichung_day"] = 1.0 if (STEM_CLASH.get(dm_s) == se_s and BRANCH_CLASH.get(dm_b) == se_b) else 0.0
    f["se_cheonguk_jichung_any"] = 1.0 if any(
        STEM_CLASH.get(ps) == se_s and BRANCH_CLASH.get(pb) == se_b for ps, pb in pillars
    ) else 0.0

    # 복음 (Same pillar as natal Day/Month/Year)
    f["se_bokeum_day"] = 1.0 if (se_s == dm_s and se_b == dm_b) else 0.0

    # 천간합 with Day Master (classic marriage/bond year indicator!)
    f["se_stem_combine_dm"] = 1.0 if STEM_COMBINE.get(dm_s) == se_s else 0.0

    # 2. 삼재 (Samjae — 3-year calamity period)
    f["se_samjae"] = 1.0 if se_b in SAMJAE_MAP[yb] else 0.0

    # 3. 공망년 (Empty branch year)
    gm = set(gongmang_branches(*chart.day))
    f["se_gongmang"] = 1.0 if se_b in gm else 0.0

    # 4. 세운 Ten Gods (stem & branch main stem)
    se_tg_s = ten_god_idx(dm_s, se_s)
    se_tg_b = ten_god_idx(dm_s, BRANCH_MAIN_STEM[se_b])
    se_grp_s = se_tg_s // 2
    se_grp_b = se_tg_b // 2
    # Spouse star year: Men -> 재성 (group 2); Women -> 관성 (group 3)
    if chart.gender == "M":
        f["se_spouse_star"] = 1.0 if (se_grp_s == 2 or se_grp_b == 2) else 0.0
        f["se_spouse_star_exact"] = 1.0 if (se_tg_s == 5 or se_tg_b == 5) else 0.0  # 정재
    elif chart.gender == "F":
        f["se_spouse_star"] = 1.0 if (se_grp_s == 3 or se_grp_b == 3) else 0.0
        f["se_spouse_star_exact"] = 1.0 if (se_tg_s == 7 or se_tg_b == 7) else 0.0  # 정관
    else:
        f["se_spouse_star"] = 0.0
        f["se_spouse_star_exact"] = 0.0

    # Career / honor star (관성 group 3 or 인성 group 4) & Wealth star (재성 group 2) & Conflict/accident (칠살=6, 상관=3, 겁재=1)
    f["se_officer_star"] = 1.0 if (se_grp_s == 3 or se_grp_b == 3) else 0.0
    f["se_wealth_star"] = 1.0 if (se_grp_s == 2 or se_grp_b == 2) else 0.0
    f["se_chilsal"] = 1.0 if (se_tg_s == 6 or se_tg_b == 6) else 0.0  # 편관/칠살
    f["se_sanggwan"] = 1.0 if (se_tg_s == 3 or se_tg_b == 3) else 0.0  # 상관
    f["se_geopjae"] = 1.0 if (se_tg_s == 1 or se_tg_b == 1) else 0.0   # 겁재

    # 5. 억부 용신운 vs 기신운 (Favorable vs Unfavorable Element Year)
    se_e_s = STEM_ELEM[se_s]
    se_e_b = BRANCH_ELEM[se_b]
    f["se_yongsin_year"] = 1.0 if (se_e_s == yongsin_elem or se_e_b == yongsin_elem) else 0.0
    # Favorable group: if 신강 -> {식상(1), 재성(2), 관성(3)}; if 신약 -> {비겁(0), 인성(4)}
    fav_groups = {1, 2, 3} if is_singang else {0, 4}
    f["se_favorable_eokbu"] = (1.0 if se_grp_s in fav_groups else 0.0) * 0.4 + (1.0 if se_grp_b in fav_groups else 0.0) * 0.6

    # 6. 조후운 (Seasonal climate helpful year)
    if mb in (11, 0, 1):
        f["se_favorable_johu"] = 1.0 if (se_e_s == 1 or se_e_b == 1) else 0.0
    elif mb in (5, 6, 7):
        f["se_favorable_johu"] = 1.0 if (se_e_s == 4 or se_e_b == 4) else 0.0
    else:
        f["se_favorable_johu"] = 0.5

    # 7. 신살운 (도화/역마/천을귀인/양인 year)
    f["se_dohwa"] = 1.0 if (se_b == DOHWA_MAP[yb] or se_b == DOHWA_MAP[dm_b]) else 0.0
    f["se_yeokma"] = 1.0 if (se_b == YEOKMA_MAP[yb] or se_b == YEOKMA_MAP[dm_b]) else 0.0
    f["se_cheoneul"] = 1.0 if (se_b in CHEONEUL_MAP[dm_s]) else 0.0
    f["se_stage12_bad"] = 1.0 if stage_12_idx(dm_s, se_b) in (6, 7, 8, 9) else 0.0  # 병·사·묘·절
    f["se_stage12_good"] = 1.0 if stage_12_idx(dm_s, se_b) in (0, 2, 3, 4) else 0.0  # 장생·관대·건록·제왕

    # 8. 대운 (10-year Luck Pillar) interactions if age & gender available
    if age_at_event is not None and chart.daeun_start_age is not None:
        dae = active_daeun_at_age(chart, age_at_event)
        if dae is not None:
            da_s, da_b = dae
            da_grp_s = ten_god_idx(dm_s, da_s) // 2
            da_grp_b = ten_god_idx(dm_s, BRANCH_MAIN_STEM[da_b]) // 2
            f["dae_favorable_eokbu"] = (1.0 if da_grp_s in fav_groups else 0.0) * 0.35 + (1.0 if da_grp_b in fav_groups else 0.0) * 0.65
            f["dae_clash_day"] = 1.0 if BRANCH_CLASH.get(dm_b) == da_b else 0.0
            f["dae_clash_se"] = 1.0 if BRANCH_CLASH.get(da_b) == se_b else 0.0  # 대운-세운 충!
            f["dae_cheonguk_se"] = 1.0 if (STEM_CLASH.get(da_s) == se_s and BRANCH_CLASH.get(da_b) == se_b) else 0.0
            # 대운 교체기 (within 1 year of a 대운 transition)
            rem = (age_at_event - chart.daeun_start_age) % 10.0
            f["dae_transition_year"] = 1.0 if (age_at_event >= chart.daeun_start_age - 1.0 and (rem <= 1.0 or rem >= 9.0)) else 0.0

    # Raw cyclical indices for hypothesis-free ML timing check
    f["se_stem"] = se_s
    f["se_branch"] = se_b
    f["se_tg_s"] = se_tg_s
    f["se_tg_b"] = se_tg_b
    f["se_b_rel_dm_b"] = (se_b - dm_b) % 12
    f["se_b_rel_y_b"] = (se_b - yb) % 12
    f["se_b_rel_m_b"] = (se_b - mb) % 12

    return f
