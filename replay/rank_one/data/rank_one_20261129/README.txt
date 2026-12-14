Single-load pressure-space witness

The public model/data tag v0.1.1 contains the reduced matrix bundle under
verification/linear_pressure/pressure_certificate_data.npz (E/A/B).
The archived V3139 INPUTS_AND_STATE.npz supplies the same arrays as E/L/R.
The SHA-256 values of these two input bundles and of load_transform.json
are recorded in rank_one_certificate.json.

From the paper source root, using Python and NumPy:

  python3 scripts/verify_rank_one_exact.py path/to/pressure_certificate_data.npz --check
  python3 scripts/verify_rank_one_exact.py path/to/pressure_certificate_data.npz --check --print-load

The first command verifies the stored z, y and lower bound 1.0185603758.
The second also emits the 57 exact rational coefficients of x = T_P y
in the ordered forcing basis. Use SOURCE_CATALOGUE.json and
source_coordinates.npz from the same public verification directory.
The selector maps x into the original 64 load positions, with zeros at
the removed inhomogeneous directions. The added transform and witness
are supplementary artifacts of this manuscript.

This lower bound is necessary for a common scaling of the reduced
pressure and gradient norm radii. Basis construction, quadrature and
finite-element assembly are assessed separately. An optional search
for a candidate witness omits --check and also requires SciPy.
