# SMK Moment Scoring

Build with `-DCARBON_ENABLE_SMK=ON` as shown in the [build instructions](../README.md#optional-scoring-at-build-time). See the [carbon water example](../examples/carbon_water_smk.yaml).

## Dense scoring

Add the following settings to a voxel-scoring-enabled YAML file to output the three moments.

```yaml
enable_voxel_scoring: true
smk_table_file: examples/SMK_table.txt
dose_to_medium: false
```

`dose_to_medium` independently controls MYGO's original physical dose output. To also save physical dose, set it to true and configure `dose_to_medium_name: dose` and `dose_to_medium_type: mhd`.

The GPU looks up the table by the charged particle's Z and pre-step energy (MeV/u). Each voxel accumulates ΔD × zd, ΔD × zdStar, and ΔD × zn separately, written to `smk/Ad`, `smk/AdStar`, and `smk/An`, all in Gy², in MHD and float32 RAW format. The three moments use the same voxel masses and dose scaling factor as the physical dose. Each batch is saved separately; merging and subsequent calculations are left to post-processing.

Lookup follows the default interpolation of the [TOPAS SMK scorer](https://github.com/vvuvv31/topas_SMK_scorer_extension). It reads pyMKM tables directly. Each Fragment section starts at the beginning of a line, elements are listed consecutively from H in order of atomic number, each section has at least two rows, and energies increase. The program uses the data in table order without sorting or checking energy order. It interpolates logarithmically in energy, clamps out-of-range energies to the endpoints, and uses the last element when Z exceeds the table's maximum Z. CellType and Parameter headers are ignored. MYGO deposits ionization loss locally and does not explicitly transport δ electrons.

## Sparse spot influence matrices

For a [Dij run](../tools/README.md), add `smk_table_file: examples/SMK_table.txt` to the TPS YAML with voxel scoring enabled and `dose_output_scale: 1`. Omit `letd_output_prefix`. Dij always writes physical dose, even when dense dose output is disabled. Omitting the table keeps the original dose-only format.

For each spot, divide each raw moment (MeV Gy) by the voxel mass and number of incident histories, converting MeV to joules once. This gives Gy² per incident primary. The three moment matrices share the retained dose rows and spot order. The discarded-energy bound applies to physical dose only. Use `--dij-relative-cutoff 0` to keep every positive dose row.

```matlab
[Dij, meta, columns, smk] = read_maigo_dij(folder, 'matrad');
assert(~isempty(smk))
% w is a column vector of incident particle counts in columns.csv order.
D = Dij * w;
Ad = smk.Ad * w;
AdStar = smk.AdStar * w;
An = smk.An * w;
mask = D > 0;
zdStar = zeros(size(D));
zdStar(mask) = AdStar(mask) ./ D(mask);
```

Divide the weighted Ad and An by D on the same mask for zd and zn. RBE and survival require a separate biological model. The matrices store additive moments.
