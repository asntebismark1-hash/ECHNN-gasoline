# Data Directory

This folder holds the three EIA weekly series required by `R/echnn_gasoline_volatility.R`. These files are **not** tracked in git (see `.gitignore`) because they're large/binary and redistributable licensing varies — download them fresh from the EIA.

## Required files

| File | Series | EIA source |
|---|---|---|
| `WPULEUS3w.xls` | Weekly U.S. Percent Utilization of Refinery Operable Capacity | https://www.eia.gov/dnav/pet/hist/LeafHandler.ashx?n=PET&s=WPULEUS3&f=W |
| `WCESTUS1w.xls` | Weekly U.S. Ending Stocks of Crude Oil | https://www.eia.gov/dnav/pet/hist/LeafHandler.ashx?n=PET&s=WCESTUS1&f=W |
| `WGTSTUS1w.xls` | Weekly U.S. Ending Stocks of Total Gasoline | https://www.eia.gov/dnav/pet/hist/LeafHandler.ashx?n=PET&s=WGTSTUS1&f=W |

## How to download

1. Visit each EIA series page above.
2. Click **Download Series History** (the `.xls` download link).
3. Save the file into this `data/` directory using the exact filenames listed above.

The script expects each file to have its data on a sheet named `"Data 1"`, with the header row starting at row 3 (i.e., `skip = 2` when read with `readxl::read_excel()`) — this matches the EIA's default export format as of this writing. If the EIA changes their export layout, update `clean_eia()` in Section 2 of the script accordingly.

## Verifying the data

After downloading, you can sanity-check the files from R:

```r
library(readxl)
readxl::excel_sheets("data/WPULEUS3w.xls")   # should include "Data 1"
head(readxl::read_excel("data/WPULEUS3w.xls", sheet = "Data 1", skip = 2))
```
