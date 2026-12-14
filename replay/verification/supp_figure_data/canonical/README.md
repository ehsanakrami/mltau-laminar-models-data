# Canonical cavity and step field data (supplement figures supp_canonical_*)

Archive (read only): `authors-archive:/local-research-20261202/runs/2026-09-15_mltau_canonical_benchmarks` (run archives inside the shard `shards/confirmation_results_0000.tar`, a link into the bulk archive).

Q1 nodal grids (u, v, p) of the final pseudo-time step of the accepted runs; nodes outside the step geometry hold NaN. `canonical.json` holds the archived scores of all nine arms (accepted flag, pressure span, divergence L2 norm, centreline RMS) and the run-row case parameters.

| array | run archive member | field.e SHA-256 |
|---|---|---|
| `cavity_Re100_n32_sh_U` | archives/confirmation/cavity_Re100_n32_sh_r0.tar.gz:field.e | b5e3412cfd045693f74be1d9c2d97d73323bcd93a6a20ec1dd6ef28f9dfd3c56 |
| `cavity_Re100_n32_physical_mrss_U` | archives/confirmation/cavity_Re100_n32_physical_mrss_r0.tar.gz:field.e | 1e1091f78e0b6a59bfb1db5591cd046d6065a2c03a9b5fe654531b8cab0209b8 |
| `cavity_Re100_n32_tuned_metric_U` | archives/confirmation/cavity_Re100_n32_tuned_metric_r0.tar.gz:field.e | d34499cc7a3fde6b884f44d3de361fdc9d850ccb42b93e82cad2adffcf79e10c |
| `cavity_Re100_n32_rdeploy_0_U` | archives/confirmation/cavity_Re100_n32_rdeploy_0_r0.tar.gz:field.e | b349b4913eba4fb83d4d966e851258fca8bbcef507ef93a80821982c560e503c |
| `bfs_Re100_n8_sh_U` | archives/confirmation/bfs_Re100_n8_sh_r0.tar.gz:field.e | deb2878aed54e0f4818c97e7d89101e43644569d98905df0b0271cb841ba35e9 |
| `bfs_Re100_n8_physical_mrss_U` | archives/confirmation/bfs_Re100_n8_physical_mrss_r0.tar.gz:field.e | d47bbb9aa2d534e879b3c6895f9a956f24c3b1d31050e9ae5a266f0807c87513 |
| `bfs_Re100_n8_tuned_metric_U` | archives/confirmation/bfs_Re100_n8_tuned_metric_r0.tar.gz:field.e | ba55d6e3e28ba5d05ba09fe7b46cbb586deeee6f15f67b6c88632ecb8e5a58d7 |
| `bfs_Re100_n8_rsecant_0_U` | archives/confirmation/bfs_Re100_n8_rsecant_0_r0.tar.gz:field.e | 3b423a87f2dfc1adb7310519372959ee34326ac8a27ad0dc5b9663127415f222 |

Scores: `scores.json` SHA-256 98d2a465c466f0fc9e694094664cc55855788fb72a80d831ceb18f41c1b1bdda; run rows: `confirmation_results.json` SHA-256 c52235be41726489f191cc81b4a95cf50369d8ddc2a6175a51157805e41452e7.
