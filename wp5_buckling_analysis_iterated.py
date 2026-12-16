"""
WP5 buckling & strength analysis - ITERATED design values
=========================================================
Same analysis as `wp5_buckling_analysis.py` (method, material, loads, rib layout and
plots are imported from there unchanged). Only the three DESIGNS below differ: they are
the iterated values from the WP4.2 stiffness solver (`user_options`, iteration of
16 Dec 2026) instead of the WP4 report Table 4.1 values.

Run:      python wp5_buckling_analysis_iterated.py
Output:   WP5_output_iterated/   (the original script still writes to WP5_output/)

Status of this iteration (rib pitch 0.60 m, 45 x 45 x 3.8 mm L-stringers):
  Design 1 - passes all checks (lowest MoS 1.06, stringer column, bay 7.40-8.08 m)
  Design 2 - passes all checks (lowest MoS 1.03, stringer column, bay 7.40-8.08 m)
  Design 3 - FAILS: root skin still 9 mm -> compressive/skin/stringer MoS < 1 for
             y = 2.0-11.6 m, web shear MoS < 1 for y = 8.6-14.0 m
"""

import os
import wp5_buckling_analysis as wp5

# Names of the stiffness-solver options -> report design numbers:
#   "Single-Cell 2-Spar"         -> Design 1
#   "Single-Cell Less Stringers" -> Design 2
#   "Multi-Cell 3-Spar Baseline" -> Design 3
# One spar thickness for all spars; stringer count = total over both skins (WP4 rule).
STRINGER = {"w": 0.045, "h": 0.045, "t": 0.0038}   # [m] A = 327.6 mm^2 (WP4: 328 mm^2)
RIB_PITCH = 0.60                                    # [m] same as the original script

DESIGNS_ITERATED = [
    {
        "name": "Design 1 - Additional stringers",
        "n_spars": 2,
        "t_skin": {"root": 0.0215, "tip": 0.0095},
        "t_front_spar": {"root": 0.0260, "tip": 0.0045},
        "t_mid_spar": None,
        "t_rear_spar": {"root": 0.0260, "tip": 0.0045},
        "n_stringers_total": {"root": 34, "tip": 14},
        "stringer": STRINGER,
        "rib_pitch": RIB_PITCH,
        "rib_positions": None,
    },
    {
        "name": "Design 2 - Thicker skin and spars",
        "n_spars": 2,
        "t_skin": {"root": 0.0215, "tip": 0.0095},
        "t_front_spar": {"root": 0.0260, "tip": 0.0045},
        "t_mid_spar": None,
        "t_rear_spar": {"root": 0.0260, "tip": 0.0045},
        "n_stringers_total": {"root": 26, "tip": 12},
        "stringer": STRINGER,
        "rib_pitch": RIB_PITCH,
        "rib_positions": None,
    },
    {
        "name": "Design 3 - Multi-cell",
        "n_spars": 3,
        "t_skin": {"root": 0.0090, "tip": 0.0080},
        "t_front_spar": {"root": 0.0090, "tip": 0.0035},
        "t_mid_spar": {"root": 0.0090, "tip": 0.0035},
        "t_rear_spar": {"root": 0.0090, "tip": 0.0035},
        "n_stringers_total": {"root": 30, "tip": 10},
        "stringer": STRINGER,
        "rib_pitch": RIB_PITCH,
        "rib_positions": None,
    },
]


if __name__ == "__main__":
    wp5.OUT_DIR = os.path.join(wp5.HERE, "WP5_output_iterated")
    os.makedirs(wp5.OUT_DIR, exist_ok=True)

    all_results = []
    for design in DESIGNS_ITERATED:
        print(f"Analysing {design['name']} (iterated) ...")
        ribs, bays = wp5.analyse_design(design)
        all_results.append((design, ribs, bays))
        wp5.write_csv(design, bays)

    for (design, ribs, bays), style in zip(all_results, wp5.DESIGN_STYLES):
        wp5.print_summary(design, bays)
        wp5.plot_per_design(design, ribs, bays, style, wp5.WP5_1_MODES, "WP5_1")
        if wp5.INCLUDE_TENSION:
            wp5.plot_per_design(design, ribs, bays, style, wp5.WP5_2_MODES, "WP5_2")
    wp5.plot_per_mode(all_results)
    wp5.plot_report_grid(all_results, wp5.WP5_1_MODES, "WP5_1", height_cm=14.0)
    if wp5.INCLUDE_TENSION:
        wp5.plot_report_grid(all_results, wp5.WP5_2_MODES, "WP5_2", height_cm=6.5)
    print(f"\nPlots and tables written to {wp5.OUT_DIR}")
