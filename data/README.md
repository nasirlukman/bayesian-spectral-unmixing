# Input data

The data are not distributed with this repository. The scripts read them from
this folder, or from the folder named by the `BSU_DATA_DIR` environment
variable, with the layout below.

All files are CSV. Spectra have wavelength in nanometres as the first column
(the index) and one spectrum per column.

```
data/
  usgs_splib07_endmembers.csv        # script 02
  powder/
    raw_endmember_replicates.csv     # script 01
    raw_mixture_replicates.csv       # script 01
    endmembers.csv                   # scripts 01, 03, 04, 05
    mixtures.csv                     # scripts 01, 03, 04, 05
    ground_truth.csv                 # scripts 03, 04, 05
  core/
    mean_spectrum.csv                # script 06
    endmembers.csv                   # script 06
    qemscan_abundance.csv            # script 06
```

| File | Content |
|---|---|
| `usgs_splib07_endmembers.csv` | USGS Spectral Library v7 reflectance, 350–2500 nm at 1 nm, with at least the columns `Calcite_WS272`, `Quartz_HS32.3B`, `Muscovite_HS146.1B`, `Kaolinite_CM9` ([Kokaly et al., 2017](https://doi.org/10.3133/ds1035)) |
| `powder/raw_*_replicates.csv` | Individual reflectance measurements, columns `<sample>_<n>` (e.g. `C1_1`, `CK1_10`) |
| `powder/endmembers.csv` | Averaged reflectance of the pure powders, columns `C1`, `Q1`, `M1`, `K1` (calcite, quartz, muscovite, kaolinite) |
| `powder/mixtures.csv` | Averaged reflectance of the mixtures, one column per sample (`CK1`, `QK2`, …) |
| `powder/ground_truth.csv` | Index = sample code; columns `calcite_vol_pct`, `quartz_vol_pct`, `muscovite_vol_pct`, `kaolinite_vol_pct` (percent) |
| `core/mean_spectrum.csv` | One column `normalized_ssa`: the observed spectrum to unmix |
| `core/endmembers.csv` | Endmember spectra on the same wavelengths, one column per endmember |
| `core/qemscan_abundance.csv` | Index = endmember name, one column `abundance` (fractions) |

The thesis measurements used illumination at 45° and viewing at 0° (the
default angles of the Hapke functions). Pass other angles to
`bsu.hapke.reflectance_to_ssa` if your geometry differs.
