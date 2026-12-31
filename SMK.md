# SMK Moment Scoring

Add the following settings to a voxel-scoring-enabled YAML file to output the three moments.

```yaml
enable_voxel_scoring: true
smk_table_file: examples/SMK_table.txt
dose_to_medium: false
```

`dose_to_medium` independently controls MYGO's original physical dose output. To also save physical dose, set it to true and configure `dose_to_medium_name: dose` and `dose_to_medium_type: mhd`.

The GPU looks up the table by the charged particle's Z and pre-step energy (MeV/u). Each voxel accumulates ΔD × zd, ΔD × zdStar, and ΔD × zn separately, written to `smk/Ad`, `smk/AdStar`, and `smk/An`, all in Gy², in MHD and float32 RAW format. The three moments use the same voxel masses and dose scaling factor as the physical dose. Each batch is saved separately; merging and subsequent calculations are left to post-processing. The sparse Dij path computes only physical dose.

Lookup follows the default interpolation of the [TOPAS SMK scorer](https://github.com/vvuvv31/topas_SMK_scorer_extension). It reads pyMKM tables directly. Each Fragment section starts at the beginning of a line, elements are listed consecutively from H in order of atomic number, each section has at least two rows, and energies increase. The program uses the data in table order without validation or sorting. It interpolates logarithmically in energy, clamps out-of-range energies to the endpoints, and uses the last element when Z exceeds the table's maximum Z. CellType and Parameter headers are ignored. MYGO deposits ionization loss locally and does not explicitly transport δ electrons.
