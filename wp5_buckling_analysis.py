"""
WP5.1 + WP5.2 - Buckling & strength margins of safety along the span
=====================================================================
AE2111-I, Group A05. Compares the three wing-box design options.
This code follows the method of the WP5 report, Chapter 2 (Sections 2.1-2.2 and the
assumptions B1-B21 of Table 2.1). Every step below names the assumption it implements.

HOW TO USE
----------
1. Put this file in the same folder as `wp4_1_final.py` and the two XFLR5 csv files
   (it imports the WP4.1 load model directly, so the loads are always up to date).
2. Fill in SECTION 1 (inputs). Only 1d (the three designs) should differ per design.
3. Run it:  python wp5_buckling_analysis.py
4. Results land in the folder WP5_output/:
     MoS_<failure mode>.png      - one plot per failure mode, all three designs overlaid
     MoS_<design name>_WP5_1.png - per design: the four WP5.1 modes (deliverable WP5.1c)
     MoS_<design name>_WP5_2.png - per design: tensile strength (deliverable WP5.2b)
     MoS_<design name>.csv       - bay-by-bay table (MoS + governing load case per mode)

WHAT IS CHECKED (per bay = the wing between two neighbouring ribs)
-----------------------------------------------------------------
  1. Spar web shear buckling       (report 2.1.2, Eq. 2.3-2.5)
  2. Skin panel buckling           (report 2.1.3, Eq. 2.6-2.7)
  3. Stringer column buckling      (report 2.1.4, Eq. 2.8-2.11)
  4. Compressive strength          (report 2.1.5, Eq. 2.12)
  5. Tensile strength              (WP5.2, switch off with INCLUDE_TENSION = False)
Margin of safety (report Eq. 2.1) = failure stress / applied stress, must be > 1.

METHOD PER BAY (report Sec. 2.1.1, assumption B5)
-------------------------------------------------
  applied stresses : loads AND section properties at the INBOARD rib y_i
  failure stresses : dimensions at the OUTBOARD rib y_i+1 (thinnest elements)
  bay length a     : y_i+1 - y_i (panel length and stringer column length)
For every load case the MoS is computed; the smallest value per mode is kept, together
with the load case that gives it.

REPORT ASSUMPTIONS IMPLEMENTED (WP5 report Table 2.1)
-----------------------------------------------------
  B1  first element to fail = failure; each mode checked separately, smallest MoS governs
  B2  ultimate loads = 1.5 x WP4 limit loads
  B3  isotropic linear-elastic AL2024-T81; elastic buckling stresses capped at yield (B19)
  B4  ribs are simple supports; each bay analysed on its own
  B5  applied stress at the inboard rib, failure stress with the outboard-rib dimensions
  B6  sigma = M z / Ixx with the WP4 stiffness model (stringers = point areas on the skin)
  B7  axial force due to thrust neglected in the normal stress
  B8  shear force carried by the spar webs only, tau_max = k_v tau_ave, k_v = 1.5
  B9  torsion: q = T / 2A per cell (two-cell system for the middle-spar design); added to
      the shear-force stress, the most critical web is checked
  B10 spar web = simply supported flat plate, k_s = 5.35 + 4/(a/b)^2, b = short side
  B11 web bending stress not combined with shear
  B12 skin panel = simply supported flat plate, k_c = 4, b = stringer pitch
  B13 stringers evenly spaced: b = w_box / (N_str/2 + 1)
  B14 each skin panel carries the largest bending stress of that skin
  B15 skin torsional shear not combined with compression
  B16 L-stringer, I about its own centroidal axis parallel to the skin
  B17 stringers pinned at the ribs: K = 1, L = rib spacing
  B18 no crippling / flexural-torsional buckling
  B19 compressive failure at the compressive yield strength, tensile failure at the
      ultimate tensile strength
  B20 normal bending stress only in the strength checks (no von Mises)
  B21 no stress concentrations, fatigue or crack propagation
Inputs taken from WP4 and the WP5 requirements (not new assumptions):
  - internal loads, load cases and sign conventions: WP4 load model (A1-A16)
  - torque about x_sc = 0.40c, as in WP4 (Table 3.4)  -> SHEAR_CENTRE
  - structural root at y_SOB = 2.0 m (WP4 A4/D5, REQ-WING-GEO-03) -> Y_ROOT
  - rib at the engine pylon station y = 8.0815 m (REQ-WING-INT-03) -> REQUIRED_RIB_STATIONS
  - critical load cases LC-2, LC-8, LC-14 at full and idle thrust (report 2.1.1)
"""

import os
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d

import wp4_1_final as wp41        # the group's WP4.1 load model

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "WP5_output")


# =============================================================================
# SECTION 1 - INPUTS
# =============================================================================

# ---- 1a. Material: AL2024-T81 (report Table 2.2) ------------------------------
# !! Replace the two strengths with the MIL-HDBK-5J values of report Table 2.2 !!
E = 72.4e9                 # [Pa] Young's modulus
NU = 0.33                  # [-]  Poisson's ratio
SIGMA_Y_COMP = 400e6       # [Pa] compressive yield strength  F_cy   (placeholder)
SIGMA_ULT = 462e6          # [Pa] ultimate tensile strength   F_tu   (placeholder)
TAU_Y = SIGMA_Y_COMP / np.sqrt(3)   # [Pa] shear yield strength (von Mises)

# ---- 1b. Wing-box shape (same for all designs, WP4 Sec. 5.2.1) ------------------
T_OVER_C = 0.121           # [-] airfoil thickness-to-chord ratio
X_FRONT_SPAR = 0.20        # [-] front spar position, fraction of local chord
X_MID_SPAR = 0.40          # [-] middle spar position (only used if n_spars = 3)
X_REAR_SPAR = 0.60         # [-] rear spar position
H_FACTOR_FRONT = 0.852     # [-] front spar height  / t_max
H_FACTOR_MID = 0.998       # [-] middle spar height / t_max
H_FACTOR_REAR = 0.782      # [-] rear spar height   / t_max

# ---- 1c. Analysis settings --------------------------------------------------
Y_ROOT = 2.0               # [m] structural root = side of body (WP4 A4, REQ-WING-GEO-03)
Y_ENGINE = wp41.Masses().y_engine    # [m] 8.0815 m = 35% semi-span, taken from the load
                                     #     model so the rib and the engine load coincide
REQUIRED_RIB_STATIONS = [Y_ENGINE]   # [m] stations that must carry a rib: engine pylon
                                     #     (REQ-WING-INT-03). Add the high-lift device and
                                     #     control-surface attachment stations (REQ-WING-INT-04).
SAFETY_FACTOR = 1.5        # limit -> ultimate (B2)
K_V = 1.5                  # [-] peak / average web shear stress (B8)
K_C = 4.0                  # [-] skin compression buckling coefficient, long plates (B12)
K_COLUMN = 1.0             # [-] stringer end fixity, pinned (B17)
LOAD_CASES = ["LC-2", "LC-8", "LC-14"]   # report 2.1.1; "all" = all 24 WP4 load cases
THRUST_SETTINGS = {"full thrust": 1.0, "idle": 0.0}
SHEAR_CENTRE = 0.40        # x_sc / c used for the torque: 0.40 as in WP4 (Table 3.4),
                           # or "centroid" to use the centroid of each design (WP4 A6)
INCLUDE_TENSION = True     # True: also run the WP5.2 tensile strength check (separate
                           #       plots). False: WP5.1 failure modes only.

# ---- 1d. THE THREE DESIGN OPTIONS  (fill in your own values) -----------------
# How to give a value that varies along the span (y = 0 at root, y = b/2 at tip):
#   constant                  : 0.004
#   linear root -> tip        : {"root": 0.010, "tip": 0.003}
#   piecewise constant (steps): {"y": [0.0, 6.0, 12.0], "value": [20, 14, 8]}
#       -> value 20 from y = 0 to 6 m, 14 from 6 to 12 m, 8 from 12 m to the tip.
#          The first y must be 0. Best put the steps on rib positions.
#   ("root" is always the value at y = 0, exactly as in WP4 Eq. 5.2-5.3.)
#
# Keys:
#   name                 label used in plots and file names
#   n_spars              2 (single cell) or 3 (two cells, middle spar)
#   t_skin               [m]  skin thickness (top skin, and bottom skin unless given)
#   t_skin_bottom        [m]  OPTIONAL bottom skin thickness (default: same as t_skin)
#   t_front_spar         [m]  front spar web thickness
#   t_mid_spar           [m]  middle spar web thickness (ignored if n_spars = 2)
#   t_rear_spar          [m]  rear spar web thickness
#   STRINGERS - give EITHER
#     n_stringers_total  [-]  {"root": N_root, "tip": N_tip}: total count over both skins,
#                             WP4 rule (Eq. 5.3-5.4): linear, rounded to an even number,
#                             half on the top skin, half on the bottom skin
#   OR
#     n_stringers_top    [-]  number of stringers on the TOP skin
#     n_stringers_bottom [-]  number of stringers on the BOTTOM skin
#   stringer             L-stringer: w = leg on the skin, h = total height of the
#                        upstanding leg, t = thickness of both legs  [m]
#                        (45 x 45 x 3.8 mm gives A = 327.6 mm^2 = WP4's 328 mm^2)
#   rib_pitch            [m]  rib spacing from Y_ROOT outwards; the nearest rib is moved
#                             onto each of the REQUIRED_RIB_STATIONS, OR
#   rib_positions        [m]  explicit list of rib y-positions (overrides rib_pitch)
#
# Values below = WP4 report Table 4.1 (one spar thickness for all spars, WP4 Sec. 4.2.3).
# NOT from WP4 (new in WP5, still to be chosen by the group): L-stringer dimensions and
# rib pitch.
DESIGNS = [
    {
        "name": "Design 1 - Additional stringers",
        "n_spars": 2,
        "t_skin": {"root": 0.012, "tip": 0.004},
        "t_front_spar": {"root": 0.013, "tip": 0.005},
        "t_mid_spar": None,
        "t_rear_spar": {"root": 0.013, "tip": 0.005},
        "n_stringers_total": {"root": 32, "tip": 12},
        "stringer": {"w": 0.045, "h": 0.045, "t": 0.0038},
        "rib_pitch": 0.60,
        "rib_positions": None,
    },
    {
        "name": "Design 2 - Thicker skin and spars",
        "n_spars": 2,
        "t_skin": {"root": 0.0125, "tip": 0.005},
        "t_front_spar": {"root": 0.014, "tip": 0.0055},
        "t_mid_spar": None,
        "t_rear_spar": {"root": 0.014, "tip": 0.0055},
        "n_stringers_total": {"root": 22, "tip": 8},
        "stringer": {"w": 0.045, "h": 0.045, "t": 0.0038},
        "rib_pitch": 0.60,
        "rib_positions": None,
    },
    {
        "name": "Design 3 - Multi-cell",
        "n_spars": 3,
        "t_skin": {"root": 0.009, "tip": 0.003},
        "t_front_spar": {"root": 0.009, "tip": 0.0035},
        "t_mid_spar": {"root": 0.009, "tip": 0.0035},
        "t_rear_spar": {"root": 0.009, "tip": 0.0035},
        "n_stringers_total": {"root": 30, "tip": 10},
        "stringer": {"w": 0.045, "h": 0.045, "t": 0.0038},
        "rib_pitch": 0.60,
        "rib_positions": None,
    },
]


# =============================================================================
# SECTION 2 - WING PLANFORM, LOAD MODEL (WP4.1) AND RIB LAYOUT
# =============================================================================
XFLR = wp41.XFLRData(os.path.join(HERE, "MainWing_a=0.00_v=10.00ms.csv"),
                     os.path.join(HERE, "MainWing_a=10.00_v=10.00ms.csv"))
WING = XFLR.wing()                 # same planform as used for the loads
B_HALF = WING.b / 2.0              # [m] half span
MASSES = wp41.Masses()
ENVELOPE = wp41.FlightEnvelope()


def spanwise(spec):
    """Turns a design input (number / root-tip dict / steps dict) into a function f(y)."""
    if spec is None:
        return None
    if isinstance(spec, (int, float)):
        return lambda y: float(spec)
    if "root" in spec:
        root, tip = spec["root"], spec["tip"]
        return lambda y: root + (tip - root) * y / B_HALF
    if "y" in spec:
        ys, vals = spec["y"], spec["value"]
        if ys[0] != 0.0:
            raise ValueError("A step distribution must start at y = 0")
        step = interp1d(ys, vals, kind="previous", bounds_error=False,
                        fill_value=(vals[0], vals[-1]))
        return lambda y: float(step(y))
    raise ValueError(f"Cannot read spanwise input: {spec}")


def stringer_counts(design, y):
    """Number of stringers (top skin, bottom skin) at station y."""
    if "n_stringers_total" in design:
        # WP4 rule, copied from the WP4.2 code (WingBoxSection.get_properties):
        # linear interpolation, truncated to an integer, then rounded to an even number.
        spec = design["n_stringers_total"]
        n_float = int(spec["root"] + (spec["tip"] - spec["root"]) * y / B_HALF)
        n_total = max(0, 2 * int(round(n_float / 2)))
        n_top = n_total // 2
        return n_top, n_total - n_top
    return (int(round(spanwise(design["n_stringers_top"])(y))),
            int(round(spanwise(design["n_stringers_bottom"])(y))))


def rib_positions(design):
    """Spanwise rib positions [m], structural root (Y_ROOT) and tip (b/2) included."""
    if design["rib_positions"] is not None:
        ribs = np.array(sorted(r for r in design["rib_positions"] if Y_ROOT < r < B_HALF),
                        dtype=float)
        ribs = np.concatenate([[Y_ROOT], ribs, [B_HALF]])
        for s in REQUIRED_RIB_STATIONS:
            if np.min(np.abs(ribs - s)) > 1e-6:
                print(f"  WARNING ({design['name']}): no rib at required station y = {s} m")
        return ribs

    pitch = design["rib_pitch"]
    ribs = np.arange(Y_ROOT, B_HALF, pitch)
    if B_HALF - ribs[-1] < 0.5 * pitch:   # avoid a tiny last bay at the tip
        ribs[-1] = B_HALF
    else:
        ribs = np.append(ribs, B_HALF)
    # move the nearest intermediate rib onto every required station (engine pylon, ...)
    for s in REQUIRED_RIB_STATIONS:
        i = 1 + np.argmin(np.abs(ribs[1:-1] - s))
        ribs[i] = s
    return np.unique(ribs)


# =============================================================================
# SECTION 3 - L-STRINGER PROPERTIES  (report Eq. 2.9-2.11, B16)
# =============================================================================
def l_stringer(w, h, t):
    """Area [m^2], own second moment of area about its centroidal axis parallel to the
    skin [m^4], and centroid height above the skin [m]."""
    A1, z1, I1 = w * t, t / 2, w * t**3 / 12                          # leg on the skin
    A2, z2, I2 = t * (h - t), t + (h - t) / 2, t * (h - t)**3 / 12    # upstanding leg
    area = A1 + A2                                                    # Eq. 2.9
    z_c = (A1 * z1 + A2 * z2) / area                                  # Eq. 2.10
    I_own = I1 + A1 * (z1 - z_c)**2 + I2 + A2 * (z2 - z_c)**2         # Eq. 2.11
    return area, I_own, z_c


# =============================================================================
# SECTION 4 - CROSS-SECTION AT A SPANWISE STATION y  (WP4 stiffness model, B6)
# =============================================================================
def cross_section(design, y):
    """
    Wing-box cross-section of `design` at span station y, built exactly as the WP4
    stiffness model: trapezoidal box, skins on the mid-line, stringers as point areas
    on the skin (B6). Coordinates: x from the leading edge, z up from the chord line.
    """
    c = float(WING.chord(y))
    t_max = T_OVER_C * c
    t_top = spanwise(design["t_skin"])(y)                               # top skin
    t_bot = spanwise(design.get("t_skin_bottom", design["t_skin"]))(y)  # bottom skin

    # --- spars: (name, x position, height, web thickness) ---
    spars = [("front", X_FRONT_SPAR * c, H_FACTOR_FRONT * t_max, spanwise(design["t_front_spar"])(y))]
    if design["n_spars"] == 3:
        spars.append(("middle", X_MID_SPAR * c, H_FACTOR_MID * t_max, spanwise(design["t_mid_spar"])(y)))
    spars.append(("rear", X_REAR_SPAR * c, H_FACTOR_REAR * t_max, spanwise(design["t_rear_spar"])(y)))
    x_spar = np.array([s[1] for s in spars])
    h_spar = np.array([s[2] for s in spars])
    w_box = x_spar[-1] - x_spar[0]

    def box_height(x):
        """Box height at chordwise position x (straight skins between the spars)."""
        return np.interp(x, x_spar, h_spar)

    # --- stringers: evenly spaced between front and rear spar (B13), point areas (B6) ---
    A_str = l_stringer(**design["stringer"])[0]
    n_top, n_bot = stringer_counts(design, y)
    x_str_top = np.linspace(x_spar[0], x_spar[-1], n_top + 2)[1:-1]
    x_str_bot = np.linspace(x_spar[0], x_spar[-1], n_bot + 2)[1:-1]
    z_str_top = +box_height(x_str_top) / 2
    z_str_bot = -box_height(x_str_bot) / 2

    # --- elements: (area, x, z, own I about the horizontal axis) ---
    elements = []
    for sign, t_skin in ((+1, t_top), (-1, t_bot)):      # top skin, bottom skin
        for i in range(len(spars) - 1):                  # one skin segment per cell
            w = x_spar[i + 1] - x_spar[i]
            dz = 0.5 * (h_spar[i + 1] - h_spar[i])       # height change of the skin
            A = t_skin * np.hypot(w, dz)
            elements.append((A, 0.5 * (x_spar[i] + x_spar[i + 1]),
                             sign * 0.25 * (h_spar[i] + h_spar[i + 1]), A * dz**2 / 12))
    for _, x, h, t in spars:
        elements.append((t * h, x, 0.0, t * h**3 / 12))
    for x, z in zip(np.concatenate([x_str_top, x_str_bot]),
                    np.concatenate([z_str_top, z_str_bot])):
        elements.append((A_str, x, z, 0.0))

    el = np.array(elements)
    A_total = el[:, 0].sum()
    x_c = (el[:, 0] * el[:, 1]).sum() / A_total
    z_c = (el[:, 0] * el[:, 2]).sum() / A_total          # neutral axis
    Ixx = (el[:, 3] + el[:, 0] * (el[:, 2] - z_c)**2).sum()

    # --- torsion: shear flow in each spar web per 1 N*m of torque (B9) ---
    if design["n_spars"] == 2:
        A_enc = 0.5 * (h_spar[0] + h_spar[1]) * w_box
        q_unit = np.array([1.0, 1.0]) / (2 * A_enc)      # q = T / 2A
    else:
        (_, x_f, h_f, t_f), (_, x_m, h_m, t_m), (_, x_r, h_r, t_r) = spars
        w1, w2 = x_m - x_f, x_r - x_m
        s1 = np.hypot(w1, 0.5 * (h_m - h_f))             # skin length of cell 1
        s2 = np.hypot(w2, 0.5 * (h_r - h_m))             # skin length of cell 2
        A1, A2 = 0.5 * (h_f + h_m) * w1, 0.5 * (h_m + h_r) * w2
        # rate of twist of each cell (times G): dtheta/dy * G = a_i1 q1 + a_i2 q2
        a11 = (s1 / t_top + s1 / t_bot + h_f / t_f + h_m / t_m) / (2 * A1)
        a12 = -(h_m / t_m) / (2 * A1)
        a21 = -(h_m / t_m) / (2 * A2)
        a22 = (s2 / t_top + s2 / t_bot + h_r / t_r + h_m / t_m) / (2 * A2)
        # equations: T = 2A1 q1 + 2A2 q2 = 1   and   twist cell 1 = twist cell 2
        q1, q2 = np.linalg.solve([[2 * A1, 2 * A2], [a11 - a21, a12 - a22]], [1.0, 0.0])
        q_unit = np.array([q1, q1 - q2, q2])             # front, middle, rear web

    return dict(y=y, chord=c, spars=spars, w_box=w_box, t_top=t_top, t_bot=t_bot,
                n_top=n_top, n_bot=n_bot, q_unit=q_unit,
                A_total=A_total, x_c=x_c, z_c=z_c, Ixx=Ixx,
                z_skin_top=+h_spar / 2, z_skin_bot=-h_spar / 2,   # skin at the spars
                z_str_top=z_str_top, z_str_bot=z_str_bot)


# =============================================================================
# SECTION 5 - FAILURE STRESSES  (report Sec. 2.1.2-2.1.5, outboard-rib dimensions, B5)
# =============================================================================
def plate_buckling_stress(k, t, b):
    """Report Eq. 2.4 / 2.6:  stress_cr = pi^2 k E / (12 (1 - nu^2)) * (t / b)^2"""
    return np.pi**2 * k * E / (12 * (1 - NU**2)) * (t / b)**2


def k_shear(a, b):
    """Report Eq. 2.5 (simply supported, B10):  k_s = 5.35 + 4 / (a/b)^2,  a >= b."""
    long, short = max(a, b), min(a, b)
    return 5.35 + 4.0 / (long / short)**2


def failure_stresses(sec, bay_length):
    """
    Failure stress of every failure mode for one bay. `sec` is the cross-section at
    the OUTBOARD rib of the bay (B5); bay_length = rib spacing a.
    Elastic buckling stresses are capped at yield (B3, B19).
    """
    fail = {}

    # 2.1.2 Spar webs: plate between the skins and two ribs, b = shorter side (B10)
    fail["tau_cr_webs"] = [min(plate_buckling_stress(k_shear(bay_length, h), t,
                                                     min(bay_length, h)), TAU_Y)
                           for _, _, h, t in sec["spars"]]

    # 2.1.3 Skin panels: b = stringer pitch = w_box / (N_str/2 + 1)  (Eq. 2.7, B12, B13)
    b_top = sec["w_box"] / (sec["n_top"] + 1)
    b_bot = sec["w_box"] / (sec["n_bot"] + 1)
    fail["sigma_cr_skin_top"] = min(plate_buckling_stress(K_C, sec["t_top"], b_top), SIGMA_Y_COMP)
    fail["sigma_cr_skin_bot"] = min(plate_buckling_stress(K_C, sec["t_bot"], b_bot), SIGMA_Y_COMP)

    # 2.1.4 Stringer column buckling: Eq. 2.8 with L = rib spacing, K = 1 (B16, B17)
    A_str, I_str = sec["A_str"], sec["I_str"]
    fail["sigma_cr_column"] = min(K_COLUMN * np.pi**2 * E * I_str / (bay_length**2 * A_str),
                                  SIGMA_Y_COMP)

    # 2.1.5 Compressive strength (Eq. 2.12, B19); tension for WP5.2 (B19)
    fail["sigma_compressive"] = SIGMA_Y_COMP
    fail["sigma_tensile"] = SIGMA_ULT
    return fail


# =============================================================================
# SECTION 6 - APPLIED STRESSES AND MARGINS  (report Sec. 2.1.1, inboard rib, B5)
# =============================================================================
def margin(failure, applied):
    """Report Eq. 2.1. applied <= 0 means the mode is not loaded -> infinite margin."""
    return failure / applied if applied > 0 else np.inf


def bay_margins(sec_in, fail, V, M, T):
    """
    MoS of all failure modes of one bay for one load case.
    sec_in : cross-section at the INBOARD rib (applied stresses, B5)
    fail   : failure stresses with the OUTBOARD-rib dimensions (Section 5)
    V, M, T: ultimate shear force [N], bending moment [Nm], torque [Nm] at the inboard rib
    Sign convention (WP4): M < 0 -> upper skin in compression; tension positive.
    """
    def sigma(z):                                        # Eq. 2.2 (B6), no axial force (B7)
        return M * (np.asarray(z) - sec_in["z_c"]) / sec_in["Ixx"]

    mos = {}

    # Spar webs: Eq. 2.3 (B8, B9); every web checked, the lowest MoS is used
    tau_shear = K_V * abs(V) / sum(h * t for _, _, h, t in sec_in["spars"])
    mos["Web shear buckling"] = min(
        margin(tau_cr, tau_shear + abs(q * T) / t)
        for (_, _, _, t), q, tau_cr in zip(sec_in["spars"], sec_in["q_unit"], fail["tau_cr_webs"]))

    # Skin: largest compressive stress of each skin, at z = +-h/2 (B14)
    comp_top = -sigma(sec_in["z_skin_top"]).min()
    comp_bot = -sigma(sec_in["z_skin_bot"]).min()
    mos["Skin buckling"] = min(margin(fail["sigma_cr_skin_top"], comp_top),
                               margin(fail["sigma_cr_skin_bot"], comp_bot))

    # Stringers: most compressed stringer (stringers on the skin, B6)
    z_str = np.concatenate([sec_in["z_str_top"], sec_in["z_str_bot"]])
    comp_str = -sigma(z_str).min() if len(z_str) else 0.0
    mos["Stringer column buckling"] = margin(fail["sigma_cr_column"], comp_str)

    # Strength: largest compressive / tensile stress in the section (B19, B20)
    all_sigma = sigma(np.concatenate([sec_in["z_skin_top"], sec_in["z_skin_bot"], z_str]))
    mos["Compressive strength"] = margin(fail["sigma_compressive"], -all_sigma.min())
    mos["Tensile strength"] = margin(fail["sigma_tensile"], all_sigma.max())
    return mos


WP5_1_MODES = ["Web shear buckling", "Skin buckling", "Stringer column buckling",
               "Compressive strength"]                 # report WP5.1 (Chapter 2)
WP5_2_MODES = ["Tensile strength"]                     # report WP5.2 (Chapter 3)
MODES = WP5_1_MODES + (WP5_2_MODES if INCLUDE_TENSION else [])


# =============================================================================
# SECTION 7 - LOAD CASES  (WP4 load model, report 2.1.1)
# =============================================================================
def load_cases_for(design):
    """The selected WP4 load cases at all thrust settings, as callable V, M, T(y).
    Numbering = WP4 report Table 2.2 (point C excluded, point H = LC-19..24)."""
    if SHEAR_CENTRE == "centroid":
        y_grid = np.linspace(0.0, B_HALF, 80)
        xc_frac = [cross_section(design, y)["x_c"] / float(WING.chord(y)) for y in y_grid]
        x_sc = interp1d(y_grid, xc_frac, kind="linear", fill_value="extrapolate")
    else:
        x_sc = float(SHEAR_CENTRE)

    cases = []
    for lc in wp41.build_wp43_load_cases(ENVELOPE):
        # The code builds 30 cases (A, D, F, C, H = LC-1..30). The WP4 report (Table 2.2)
        # drops point C (Sec. 3.3) and numbers point H as LC-19..24 -> use report numbering.
        if lc.point == "C":
            continue
        number = int(lc.case_id.split("-")[1])
        case_id = f"LC-{number - 6}" if lc.point == "H" else lc.case_id
        if LOAD_CASES != "all" and case_id not in LOAD_CASES:
            continue
        for thrust_name, scale in THRUST_SETTINGS.items():
            case = wp41.LoadCase(**{**lc.__dict__, "case_id": case_id, "thrust_scale": scale})
            r = wp41.internal_loads(case, WING, XFLR, MASSES, x_sc_frac=x_sc,
                                    safety_factor=SAFETY_FACTOR)      # B2
            label = f"{case_id} ({lc.weight_label.split(':')[0]}, pt {lc.point}, n={lc.n:+.1f}, {thrust_name})"
            cases.append((label, r["S_fn"], r["M_fn"], r["T_fn"]))
    return cases


# =============================================================================
# SECTION 8 - ANALYSE ONE DESIGN, BAY BY BAY  (B4, B5)
# =============================================================================
def analyse_design(design):
    ribs = rib_positions(design)
    cases = load_cases_for(design)
    A_str, I_str, _ = l_stringer(**design["stringer"])
    eps = 1e-4                                           # stay just inside the bay

    bays = []
    for y_in, y_out in zip(ribs[:-1], ribs[1:]):
        a = y_out - y_in                                 # rib spacing = bay length
        sec_in = cross_section(design, y_in + eps)       # applied stresses (B5)
        sec_out = cross_section(design, y_out - eps)     # failure stresses (B5)
        sec_out.update(A_str=A_str, I_str=I_str)
        fail = failure_stresses(sec_out, a)

        worst = {m: (np.inf, "-") for m in MODES}        # (MoS, governing load case)
        for label, V_fn, M_fn, T_fn in cases:
            y = y_in + eps
            mos = bay_margins(sec_in, fail, float(V_fn(y)), float(M_fn(y)), float(T_fn(y)))
            for m in MODES:
                if mos[m] < worst[m][0]:
                    worst[m] = (mos[m], label)
        bays.append(dict(y_start=y_in, y_end=y_out, **worst))
    return ribs, bays


# =============================================================================
# SECTION 9 - OUTPUT: TABLES AND PLOTS
# =============================================================================
DESIGN_STYLES = [dict(color="#257de0", ls="-"),      # fixed categorical order,
                 dict(color="#f47230", ls="--"),     # line style as second encoding
                 dict(color="#00b894", ls="-.")]
MOS_PLOT_MAX = 20.0                                  # MoS above this is clipped in plots


def safe_name(text):
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")


def write_csv(design, bays):
    path = os.path.join(OUT_DIR, f"MoS_{safe_name(design['name'])}.csv")
    with open(path, "w") as f:
        f.write("y_start [m],y_end [m]," + ",".join(f"MoS {m},governing case {m}" for m in MODES) + "\n")
        for b in bays:
            cells = [f"{b['y_start']:.3f}", f"{b['y_end']:.3f}"]
            for m in MODES:
                cells += [f"{b[m][0]:.4g}", b[m][1]]
            f.write(",".join(cells) + "\n")


def mos_steps(ribs, bays, mode):
    values = np.array([b[mode][0] for b in bays])
    return np.minimum(values, MOS_PLOT_MAX)


def style_axis(ax, title):
    ax.set_yscale("log")
    ax.set_ylim(0.3, MOS_PLOT_MAX * 1.05)
    ax.axhline(1.0, color="#444444", lw=1.0, ls=":")
    ax.text(0.995, 1.0, " MoS = 1", transform=ax.get_yaxis_transform(),
            ha="right", va="bottom", fontsize=8, color="#444444")
    ax.set_title(title, fontsize=10, loc="left")
    ax.grid(True, which="major", color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def plot_per_mode(all_results):
    for mode in MODES:
        fig, ax = plt.subplots(figsize=(8, 4.2))
        for (design, ribs, bays), st in zip(all_results, DESIGN_STYLES):
            ax.stairs(mos_steps(ribs, bays, mode), ribs, baseline=None, lw=1.8, label=design["name"], **st)
        style_axis(ax, f"{mode} - margin of safety per bay (ultimate loads)")
        ax.set_xlabel("Spanwise position y [m]")
        ax.set_ylabel(f"Margin of safety [-] (clipped at {MOS_PLOT_MAX:g})")
        ax.set_xlim(Y_ROOT, B_HALF)
        ax.legend(frameon=False, fontsize=8.5, loc="upper left")
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_DIR, f"MoS_{safe_name(mode)}.png"), dpi=200)
        plt.close(fig)


def plot_per_design(design, ribs, bays, style, modes, tag):
    """One figure per design per work package: `modes` stacked, saved as ..._<tag>.png"""
    fig, axes = plt.subplots(len(modes), 1, sharex=True, squeeze=False,
                             figsize=(8, 1.2 + 2.2 * len(modes)))
    axes = axes[:, 0]
    for ax, mode in zip(axes, modes):
        ax.stairs(mos_steps(ribs, bays, mode), ribs, baseline=None, lw=1.8, **style)
        style_axis(ax, mode)
        ax.set_ylabel("MoS [-]")
    axes[-1].set_xlabel("Spanwise position y [m]")
    axes[-1].set_xlim(Y_ROOT, B_HALF)
    fig.suptitle(f"{design['name']} - {tag.replace('_', '.')}: margin of safety per bay "
                 f"(ultimate loads, clipped at {MOS_PLOT_MAX:g})", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, f"MoS_{safe_name(design['name'])}_{tag}.png"), dpi=200)
    plt.close(fig)


def plot_report_grid(all_results, modes, tag, height_cm):
    """
    One figure for the report, drawn at its printed size (16 cm wide) so the text is
    readable without scaling: rows = failure modes, columns = designs, shared axes.
    Saved as vector PDF (for LaTeX) and PNG. Include it with width=\\textwidth.
    """
    cm = 1 / 2.54
    with plt.rc_context({"font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
                         "xtick.labelsize": 7, "ytick.labelsize": 7}):
        fig, axes = plt.subplots(len(modes), len(all_results), sharex=True, sharey=True,
                                 squeeze=False, figsize=(16 * cm, height_cm * cm))
        for col, ((design, ribs, bays), st) in enumerate(zip(all_results, DESIGN_STYLES)):
            for row, mode in enumerate(modes):
                ax = axes[row, col]
                ax.axhspan(0.1, 1.0, color="#f3f3f3", lw=0)          # MoS < 1 = failure
                ax.axhline(1.0, color="#444444", lw=0.8, ls=":")
                ax.stairs(mos_steps(ribs, bays, mode), ribs, baseline=None, lw=1.3,
                          color=st["color"])
                ax.set_yscale("log")
                ax.set_ylim(0.3, MOS_PLOT_MAX * 1.05)
                ax.set_xlim(Y_ROOT, B_HALF)
                ax.grid(True, which="major", color="#e6e6e6", lw=0.5)
                ax.set_axisbelow(True)
                for spine in ("top", "right"):
                    ax.spines[spine].set_visible(False)
                if row == 0:
                    ax.set_title(design["name"].split(" - ")[0] + "\n" + design["name"].split(" - ")[-1])
                if col == 0:
                    ax.set_ylabel(f"{mode}\nMoS [-]")
                if row == len(modes) - 1:
                    ax.set_xlabel("y [m]")
        fig.align_ylabels(axes[:, 0])
        fig.tight_layout(pad=0.3, h_pad=0.6, w_pad=0.4)
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(OUT_DIR, f"MoS_report_{tag}.{ext}"), dpi=300)
        plt.close(fig)


def print_summary(design, bays):
    print(f"\n=== {design['name']} ===")
    print(f"{'Failure mode':<26}{'min MoS':>9}   {'bay [m]':<15}governing load case")
    for m in MODES:
        b = min(bays, key=lambda bb: bb[m][0])
        status = "" if b[m][0] > 1 else "   <-- FAILS"
        print(f"{m:<26}{b[m][0]:>9.2f}   {b['y_start']:5.2f}-{b['y_end']:5.2f}    {b[m][1]}{status}")


# =============================================================================
# SECTION 10 - RUN
# =============================================================================
if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    all_results = []
    for design in DESIGNS:
        print(f"Analysing {design['name']} ...")
        ribs, bays = analyse_design(design)
        all_results.append((design, ribs, bays))
        write_csv(design, bays)

    for (design, ribs, bays), style in zip(all_results, DESIGN_STYLES):
        print_summary(design, bays)
        plot_per_design(design, ribs, bays, style, WP5_1_MODES, "WP5_1")
        if INCLUDE_TENSION:
            plot_per_design(design, ribs, bays, style, WP5_2_MODES, "WP5_2")
    plot_per_mode(all_results)
    plot_report_grid(all_results, WP5_1_MODES, "WP5_1", height_cm=14.0)   # fits with text
    if INCLUDE_TENSION:
        plot_report_grid(all_results, WP5_2_MODES, "WP5_2", height_cm=6.5)
    print(f"\nPlots and tables written to {OUT_DIR}")
