# Architecture

`DataSource` implementations provide validated rows. `SyntheticSource` creates issuer-level bonds using a Nelson–Siegel curve and known spread truth. Issuer-disjoint splits feed pricing and spread models, then calibration and evaluation. The command-line interface orchestrates the deterministic flow; no component requires network access. A future `CsvSource` accepts bond observations after schema validation.

