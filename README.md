# scMAP

A simplified single-cell MS workflow focused on full-scan consensus m/z generation.

Workflow:
1. Load Thermo RAW/TXT data
2. Optional mass offset and scan-range cut
3. Build ROI-style full-scan consensus m/z features
4. Export
   - raw peak list ordered by scan
   - long-format consensus assignment table
   - scan × consensus_m/z intensity matrix

Public `Process` methods:
- `load()`
- `pre_process()`
- `gen_consensus()`
- `gen_mat()`
- `summary()`
- `save()`
- `get_mat_dict()`
- `get_consensus_dict()`
- `get_consensus_mz_dict()`
- `reset()`

Key parameters in `gen_consensus()`:
- `abs_tol`: absolute mass tolerance in Da
- `ppm`: relative mass tolerance in ppm
- `min_occ`: minimum number of scans required for a consensus feature
- `max_gap`: maximum number of missing scans allowed when extending an ROI
