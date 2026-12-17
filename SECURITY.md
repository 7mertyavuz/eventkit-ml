# Security

Report vulnerabilities privately through GitHub's **Report a vulnerability**
option when available. Otherwise ask the maintainer for a private channel
without posting exploit details. Include the affected revision, impact and
a minimal reproduction with synthetic data. Coordinate disclosure before
publishing details.

Fixes target the latest main branch. Load trusted numeric arrays only.
The CLI disables pickle loading, but oversized files, dense voxel grids,
sorting and SVG rendering can still exhaust memory. Check dimensions and
choose output paths carefully. Existing output files can be overwritten.
