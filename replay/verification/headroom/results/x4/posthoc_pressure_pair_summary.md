# Pressure-pair control of the rule tests (post hoc)

Pressure pair (fitted on 216 training cases for log e_p alone): c_M = 0.4947, c_C = 0.00781; family pair: c_M = 0.4603, c_C = 0.00781.

Geometric means over the cases of a group of the error of the first arm relative to the second (pressure, velocity; cases; cases in which the first arm has the lower pressure error).

| ratio | group i | group ii | group iii |
|---|---|---|---|
| pressure_pair / family_pair | 1.008, 1.015 (24; 12) | 1.054, 1.009 (12; 1) | 0.966, 0.996 (4; 4) |
| percase_pressure_pair / family_pair | 0.960, 1.027 (24; 24) | 0.807, 0.953 (12; 12) | 0.536, 0.968 (4; 4) |
| family_pair_c0 / family_pair | 0.993, 0.997 (24; 24) | 0.995, 0.999 (12; 6) | 0.995, 0.997 (4; 4) |
| percase_pair / family_pair | 0.975, 0.988 (24; 15) | 0.809, 0.947 (12; 12) | 0.536, 0.966 (4; 4) |
| percase_pressure_pair / percase_pair | 0.984, 1.040 (24; 24) | 0.998, 1.006 (12; 12) | 0.999, 1.002 (4; 3) |
| R3 / family_pair | 0.756, 1.097 (24; 24) | 0.805, 1.016 (12; 8) | 9.921, 2.896 (4; 0) |
| R4 / family_pair | 0.650, 1.036 (24; 24) | 0.529, 0.927 (12; 11) | 4.282, 1.210 (4; 0) |
| R3 / pressure_pair | 0.750, 1.080 (24; 24) | 0.763, 1.007 (12; 8) | 10.269, 2.906 (4; 0) |
| R4 / pressure_pair | 0.645, 1.020 (24; 24) | 0.502, 0.918 (12; 11) | 4.432, 1.214 (4; 0) |
| R3 / percase_pressure_pair | 0.788, 1.068 (24; 24) | 0.997, 1.067 (12; 7) | 18.525, 2.992 (4; 0) |
| R4 / percase_pressure_pair | 0.677, 1.008 (24; 24) | 0.656, 0.973 (12; 9) | 7.996, 1.250 (4; 0) |

Starts of the new arms by group: {"pressure_pair": {"i": {"given": 24}, "ii": {"given": 9, "interpolant": 3}, "iii": {"given": 4}}, "percase_pressure_pair": {"i": {"given": 24}, "ii": {"given": 12}, "iii": {"given": 4}}, "family_pair_c0": {"i": {"given": 24}, "ii": {"given": 10, "interpolant": 2}, "iii": {"given": 4}}}

Per-case pressure pairs: {"i": {"cases": 24, "cM_min": 0.33983929501055793, "cM_max": 0.8706551893382214, "cC_on_lower_bound": 24, "cC_max": 0.007812500000000002}, "ii": {"cases": 12, "cM_min": 0.038214151830453263, "cM_max": 0.5029101218261117, "cC_on_lower_bound": 9, "cC_max": 2.3644406529732898}, "iii": {"cases": 4, "cM_min": 0.9320703793115754, "cM_max": 4.0, "cC_on_lower_bound": 4, "cC_max": 0.007812500000000002}}
