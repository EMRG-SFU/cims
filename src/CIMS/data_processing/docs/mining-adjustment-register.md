# Mining adjustment register

`mining-adjustment-register.csv` lists every adjustment made while fitting the mining build (Phase 3a) to Canadian data, one row per change. It's meant for the audit: deciding which adjustments stand, which need better data, and which point to a larger model or data change.

- **Full reasoning:** `decisions.md` (rows M17-M37). Each config row also carries its own basis in its `basis` or `rationale` column. The mining plan (`C:\_dev\phase-3a_mining_plan.md`, items 13 and 14) holds the narrative and results.
- **Columns:**
  - `layer`: where the change sits:
    - `activity`: production data;
    - `technology-database`: the CIMS copy of tech_data, logged in `C:\_dev\tech_data\cims\hierarchy-change-requests.md`;
    - `cims-build`: the mining config and code;
    - `ceedc-target`: the CEEDC extract;
    - `check`: comparison only.
  - `kind`:
    - `data-correction`: a source value replaced by better evidence;
    - `calibration-to-facility`: set from facility data such as GHGRP or company reports;
    - `calibration-to-target`: set so the build fits the CEEDC target;
    - `judgement`;
    - `structural`: a model change;
    - `source-data`: a new input.
  - `larger-fix`: the data or model change that would replace the adjustment.
  - `ceedc`: whether the finding bears on the CEEDC database revision. Those findings are collected in `C:\_dev\ceedc\database\review\mining-target-findings_2026-12-11.md`.
- **Calibration-to-target rows** (A26, A32, A34) are the weakest: they make the build agree with CEEDC rather than test it. Review them first.
