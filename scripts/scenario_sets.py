"""The two sets of scenarios that the figures and tables are made with (scripts 13, 14, 18, 19, 22 and 23).

The main outputs have the five principal SSPs. Copies with an '-all-ssps' filename suffix add ssp434, ssp460
and ssp534-over (CMIP6) and scen7-hl (CMIP7), which far fewer models ran.
"""

CORE = ['ssp119', 'ssp126', 'ssp245', 'ssp370', 'ssp585']
ALL = ['ssp119', 'ssp126', 'ssp434', 'ssp534-over', 'ssp245', 'ssp460', 'ssp370', 'ssp585']

# filename suffix -> scenarios. The main set is last, so that loops over this leave it in place.
SCENARIO_SETS = {'-all-ssps': ALL, '': CORE}

CMIP7_CORE = ['scen7-vl', 'scen7-m', 'scen7-h']
CMIP7_ALL = ['scen7-vl', 'scen7-hl', 'scen7-m', 'scen7-h']
CMIP7_SCENARIO_SETS = {'-all-ssps': CMIP7_ALL, '': CMIP7_CORE}
