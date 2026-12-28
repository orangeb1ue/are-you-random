# Datasets & Acquisition Guide

To respect upstream licensing and participant privacy, **raw human trial logs, participant UUIDs, and free-text survey responses are NOT redistributed in this repository**. Instead, all experiments fetch and verify exact pinned upstream commits locally.

## 1. Pinned Upstream Sources (`configs/data_manifest.json`)

| Dataset | Upstream Repo | Pinned Commit | Cohort & Scale | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Primary (Human vs. Bot)** | `erik-brockbank/hm_rps_public` | `77edd3a54741433e550a68bd5c9248086b05e676` | 183 clean players × 300 rounds = 54,900 trials (120 timeouts masked → **54,780** valid moves; **54,600** eval rounds `t ≥ 2`) | Repo code MIT; human data from Brockbank & Vul (2024) |
| **External (Human vs. Human)** | `erik-brockbank/rps-dyads` | `a628d10631cd3d9bdcaf929d7ae97d0e1f60dbc3` | 53 complete dyads (106 humans × 300 rounds = 31,800 trials; 28 timeouts masked → **31,772** valid moves; **31,669** eval rounds `t ≥ 2`) | No standalone upstream LICENSE; fetch directly for reproduction |

## 2. Exact SHA-256 Checksums of Required CSVs

- `hm_rps_public/data/human_data/rps_human_trial_data.csv` (`26,264,923 B`):
  `98d752e32a3b6ad8a78b48b5117b9ffdbecce5ecb6bcb591cbc9652fbecf8a53`
- `hm_rps_public/data/human_data/data_processed/rps_human_trial_data_summary.csv` (`25,186 B`):
  `a647ad13ba2fadad70e3254e12b99e993f1a15d718ef6c8cc377f88a6bc3ac23`
- `hm_rps_public/data/human_data/data_processed/rps_human_slider_data.csv` (`169,797 B`):
  `d4b3fa907e59461872cca5b160e210c7a1c4413f5f6e50f23cff4627e752aa43`
- `hm_rps_public/data/human_data/data_processed/rps_human_free_resp_data.csv` (`71,672 B`):
  `e79c1bdb0654a487d9f04cb1f145b019979c7ed90d7b1a910a47e0f78b8f420b`
- `rps-dyads/data/rps_v1_data.csv` (`4,266,271 B`):
  `1edf0ca28cabac6be32edf19d48c366d87fb333bf1790b9646eb5d8888ae7fae`

## 3. Fetching & Verifying Locally (Windows / Linux / macOS)

```bash
# Clone exact pinned commits into data/external/ and verify all SHA-256 checksums
python scripts/download_data.py

# Re-verify already downloaded data without network access
python scripts/download_data.py --verify-only
```

The fetcher never overwrites an existing mismatched dataset directory unless `--force` is explicitly provided.
