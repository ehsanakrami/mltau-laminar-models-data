# Smooth-lid cavity transfer data (supplement figure supp_cavity_transfer_fields)

Archive (read only): `authors-archive:/local-research-20261202/runs/2026-10-20_mltau_visual_novelty_audit/local_release_QA55_extension/physical_v3/figure`

| file | content | source | source SHA-256 |
|---|---|---|---|
| cavity_transfer.npz `ref_flow`, `ref_p` | computed Q2/Q1 reference (n = 384): (u, v) on the 129^2 display grid, mean-free pressure on all 385^2 reference pressure vertices | cavity_plot_data.npz | 8727ac3e8c1519d40561862b257299d418bc1c136adaac3caf6b5ba0c802fdb6 |
| cavity_transfer.npz `<arm>_U` | Q1 nodal values (u, v, mean-free p) of the 8 x 8 runs (SH, same-target constant, pressure ridge), taken at the coarse nodes of the display grids; the plotting script re-samples them and checks every archived sample | cavity_plot_data.npz | 8727ac3e8c1519d40561862b257299d418bc1c136adaac3caf6b5ba0c802fdb6 |
| cavity_transfer.json | finite-element error norms against the reference | PLOT_DATA_RECEIPT.json | d323018eb2c494d20f6fe29d7f6a297a141869ecd3a66faba2c6c2e0aaadee43 |

