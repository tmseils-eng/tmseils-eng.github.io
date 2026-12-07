Find My Fit | LRVS-Fashion data preparation

1. Extract this ZIP completely into a normal folder (do not run inside the ZIP).
2. Double-click Run_Real_Data.cmd on Windows. This uses your installed Python 3,
   installs pyarrow from PyPI, downloads and verifies the public 77.3 MB test
   product file and the optional official MobileNetV3-Small weights, then extracts
   a fixed-seed subset of 240 paired photos into a ZIP. A verified products.parquet
   already in your Downloads folder will be reused.
3. When it says SUCCESS, upload FindMyFit_Real_Data.zip to the chat.

This helper exports data, not measured retrieval results. It does not download the
large distractor set. The paired subset is not the official leaderboard protocol.
The dataset is for non-commercial research only; do not redistribute the raw
photos on a public website. Original source: https://doi.org/10.5281/zenodo.11189943
