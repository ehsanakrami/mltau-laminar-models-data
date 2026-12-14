# Feedback-safeguard fields (plotted arrays)

Regenerate: `python3 scripts/plot_elev_supp_safeguard_fields.py`; rebuild from the archive with `--extract`.

| file | content |
|---|---|
| cavity.npz | smooth-lid cavity, nu = 0.08, n = 8; 192 x 192 pixel centres on [0,1]^2 (float32) |
| outlet.npz | split outlet, nu = 0.04, n = 16; 360 x 192 pixel centres on [0,3]x[0,1], NaN in the splitter plate |
| per arm | `<arm>__speed` |u_h|, `<arm>__e_u` |u_h - u_ref|, `<arm>__e_p` (p_h - mean p_h) - (p_ref - mean p_ref); reference n = 384 Q2/Q1 |
| *.json | case, archived integrated L2 errors (velocity, raw and gauge-free pressure) and ratios to SH, extrema |
| SOURCES.json | archive sources and SHA-256 |

Arms: `sh` SH; `physical_mrss` metric with unit multipliers ("physical MRSS"); `tuned_metric` tuned pair;
`rdeploy_0_none` R_D (corpus A), unrelaxed feedback; `rdeploy_0_aitken` R_D (corpus A), safeguarded-Aitken feedback.

## Archive sources (read-only) and SHA-256 (run runs_2026-09-15_mltau_feedback_safeguard)
- confirmation_results.json (field records; fields in shards/confirmation_results_000{0,1,2}.tar): 8faf83a964692569fbb7b9db612ee96112e7337c79b43401b5d82050bb8e65b6
- reference384_results.json (n = 384 references; shards/reference384_results_0000.tar): 05b9d62b587fd8289d2d61272398f9cbd6b67feaa4b900f97d6ddede0b1b8d17
- physical_analysis.json (archived error norms): 68f48af318b2b21e0334ae39e3d87c0016f6c9d5f4c1966684b86d38527f673f
- figures.py (generator of the former figure; same SHA-256 as recorded by the earlier figure audit): d9a5f0f3ea6306547889bac022e071f5779b9a67570c8aff30b72671ca8d6935
Every Exodus field is checked against its recorded SHA-256 before use.

## Checks done by --extract
- Velocity, raw-pressure and gauge-free pressure L2 errors recomputed with the study's own common-mesh Gauss rule
  (6 x 6 points on the n = 384 cells) equal physical_analysis.json to <= 1.2e-14 relative for all ten fields.
- Split outlet ratios to SH (metric 0.4152/0.4752/0.6813, tuned pair 0.4288/0.2959/0.3560, R_D unrelaxed
  0.3560/0.5380/0.7806 for u / p_g / p_raw) equal the table printed with the figure in the supplement.
