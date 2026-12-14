# Release checklist

- [x] New GitHub repository exists; SSH and connected-app access verified.
- [x] Original repository MIT licence preserved.
- [x] MIT licence and open archive publication finalized.
- [x] Three selected numerical assets screened for solver/training sources, secrets and private runtime paths.
- [x] Initial inference tests and immutable model hashes pass.
- [x] Public data coverage and missing tiers are stated explicitly.
- [x] Zenodo record created; DOI: 10.5281/zenodo.24046881.
- [x] Three numerical assets deposited; checksums bind local and remote bytes.
- [x] Archive publication activates the DOI and public download URLs.
- [x] GitHub release tag bound to the verified commit and archived version.
- [x] Citation metadata and manuscript data statement refer to that exact version.

The underlying research qualification limits remain unchanged. No core solver or training implementation belongs in this release. The accompanying manuscript retains separate author-review and submission requirements.

## Release 0.2.0

- [x] Replay tree taken from the package verified with the manuscript (checksums in `replay/SHA256SUMS`).
- [x] Machine paths and the user name in archived logs replaced by placeholders; no other change.
- [x] No working notes, private solver source or training code in the tree.
- [x] Solver tests, scoring tests and byte-for-byte regeneration of the generated files pass.
- [x] `MANIFEST.json` rebuilt with `scripts/build_inventory.py`; `scripts/verify_inventory.py` passes.
- [ ] Archive deposit with a DOI for version 0.2.0.

