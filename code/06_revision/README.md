# 06_revision: analyses added in the major revision (version 1.1.0)

Run these in the same working directory as the version 1.0.0 pipeline, after steps 1–5, because they read its intermediate layers. Earth Engine scripts read the service-account key from the file named in `GEE_KEY`.

| Script | Purpose | Result in the article |
|---|---|---|
| `revision_analyses.py` | Gap-filling test, raw versus season-centred LST, alternative indices (PC1+PC2, equal weights), Monte Carlo priors, power and permutation tests of the corridor validation, coordinate-uncertainty subsets. Cells in the order they were run. | Tables S25–S27, S30–S32; Fig. S6 |
| `gapfill_sources.py` | Sources rebuilt from hotspot persistence with gap-filled pixels treated as missing | Table S25 |
| `source_thresholds.py` | Sources and bird validation for alternative RSEI, age and hotspot-share thresholds | Table S29 |
| `source_thresholds_disturbance.py` | The same for disturbance thresholds 0.20 and 0.30 (argument: threshold) | Table S29 |
| `fix_tpi.py` | Rebuilds the topographic position index (elevation minus its 1 km circular mean) on the 100 m grid | Table S28 |
| `fetch_r15.py` | GHSL built-up surface and population for 1990 and their 1990–2020 change | Table S28 |
| `drivers_tc.py` | Trend model with time-consistent human-pressure predictors | Table S28 |
| `val_jitter.py` | Positional-error Monte Carlo for the bird validation (arguments: radius in m, replicates) | Table S32 |
| `esp_variants.py` | ESP zones under each alternative decision rule (argument `src200` reruns only the source-changing variants) | Table S33 |
| `restore_r19.py` | Restoration with 100 random replicates and recovery after 5, 10 and 20 years (arguments: replicates, guild) | Tables S24, S34; Fig. 16c |
| `fetch_worldcover_tiles.py` | ESA WorldCover 2021 at 100 m, fetched in row tiles because a single request is too large | used by `03_connectivity/step3_post.py` |

For the terrestrial and hornbill Omniscape runs, set `OMNI_SOLVER=cholmod` before `circuitscape_omniscape/cs_run.jl`; the default conjugate-gradient solver did not converge for their larger windows.
