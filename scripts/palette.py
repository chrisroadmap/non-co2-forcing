"""Colour palette for the CMIP7 figures, copied from cmip7-analysis/scripts/figstyle.py.

The dataviz reference palette in fixed slot order (never cycled), and the CMIP7 scenario colours. The amber
of `scen7-m` is below 3:1 contrast, so always label it with a legend.
"""

SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SCEN_COLOR = {"vl": SLOTS[0], "hl": SLOTS[6], "m": SLOTS[3], "h": SLOTS[7],
              "vl-cf": "#2433a8", "ssp2-com": SLOTS[2]}
TRACK_COLOR = {"historical": SLOTS[0], "esm-hist": SLOTS[1]}

# CMIP7 EBM calibrations, by length of the abrupt-4xCO2 run used (scripts 04, 05 and 07)
CALIBRATION_COLOR = {"150 yr": SLOTS[0], "300 yr": SLOTS[1], "full": SLOTS[2]}
