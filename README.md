# WP5 – Wing-box buckling and strength analysis (AE2111-I, Group A05)

Computes the spanwise margin of safety per rib bay for the three wing-box design options:

| WP5.1 (compression / shear) | WP5.2 (tension) |
|---|---|
| spar web shear buckling, skin buckling, stringer column buckling, compressive strength | tensile strength |

The method follows Chapter 2 of the WP5 report. Each step in the code is commented with the
assumption number (B1–B21, report Table 2.1) it implements.

## Files

| File | What it is |
|---|---|
| `wp5_buckling_analysis.py` | The WP5 analysis. **All inputs are in SECTION 1 at the top.** |
| `wp5_buckling_analysis_iterated.py` | Same analysis with the **iterated** design values from the WP4.2 stiffness solver (16 Dec). Imports the method from `wp5_buckling_analysis.py`, so only the designs differ. Writes to `WP5_output_iterated/`. Status: Designs 1 and 2 pass, Design 3 fails inboard. |
| `wp4_1_final.py` | WP4.1 internal-load model, copied unchanged from [WP4-wingbox-design](https://github.com/antitheplayer/WP4-wingbox-design) (commit `b2253af`). |
| `MainWing_a=*.csv` | XFLR5 spanwise data used by the load model. |

If the load model changes in the WP4 repo, copy the new `wp4_1_final.py` here as well.

## Run

```bash
pip install -r requirements.txt
python wp5_buckling_analysis.py
```

It runs in a few seconds and writes everything to `WP5_output/`:

- `MoS_report_WP5_1.pdf`, `MoS_report_WP5_2.pdf`: figures sized for the report (16 cm wide)
- `MoS_<design>_WP5_1.png`, `MoS_<design>_WP5_2.png`: one figure per design
- `MoS_<failure mode>.png`: the three designs overlaid for each failure mode
- `MoS_<design>.csv`: margin of safety and governing load case for every bay

## Still to fill in (SECTION 1 of the script)

- `SIGMA_Y_COMP`, `SIGMA_ULT`: currently placeholders (400 / 462 MPa). Use the MIL-HDBK-5J values from report Table 2.2.
- `DESIGNS`: currently the WP4 Table 4.1 designs, which do not yet pass. Enter the final WP5 sizing here.
- `rib_pitch`: currently 0.60 m. 0.553 m puts a rib exactly on the engine station with equal bays.
- `REQUIRED_RIB_STATIONS`: add the high-lift device and control-surface attachment stations.
