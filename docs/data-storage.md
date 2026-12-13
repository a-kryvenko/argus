# Data storage

Store offline research datasets on the data volume at `data/mnt`. Use lowercase, hyphenated source and product names. For joined data, name the constituent sources and record them in the dataset manifest.

| Path under `data/mnt` | Contents |
| --- | --- |
| `raw/<source>/<product>/` | Downloaded source files and capture receipts. |
| `clean/<source>/<product>/` | Normalized observations. |
| `processed/<sources>/<product>/` | Derived features and joined tables. |
| `training/<sources>/<dataset>/<split-or-version>/` | Training, calibration and evaluation inputs, with preparation metadata and feature snapshots. |
| `experiments/<sources>/<study>/<run>/` | Offline experiment outputs. |

Examples include `raw/nasa-omni/omni2/hourly/`, `clean/noaa-goes/euvs-and-xrs/` and `training/nasa-omni-and-nso-gong/lead-hour-rows/2010_2024/`. Keep provider, product, cadence, time coverage and input checksums with each version. Write to the canonical path directly. Legacy runs retain their run IDs under `data/mnt/experiments/`. Offline revalidation, benchmark inputs and reports live under the mount as well.

`notebooks/lib/research_support/storage_locations.json` maps paths in frozen receipts to current locations. Runtime data and published artifacts follow the application configuration and deployment mounts. The `data/mnt` entry connects the workspace to its data volume.
