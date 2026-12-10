# Electric vehicle charging research materials

These files support a study of facility expansion and recorded charging activity in one operator network in Chinese cities from 2016 to 2023. The registry contains 334 cities. Of these, 293 have facility records, 123 have positive recorded activity and 36 have continuous observations from 2019 through 2023.

## Using the files

Each analysis has a Python entry point in `code/`. The files in `data/figures/` contain the numbers used in each figure. Each CSV in `data/tables/` holds one published table at its displayed precision. The analysis scripts read the panels and other inputs in `data/`. They save figures and calculated results in `output/`. They also render the supplied table CSVs as HTML so that readers can view the published estimates, intervals and counts with their original rounding.

From the repository root, install the dependencies and run the entry for the analysis of interest. The commands below render the coverage figure and its associated tables.

```sh
python -m pip install -r requirements.txt
python code/coverage.py
```

Examples use Python 3.12. To draw the city reliability figure from its supplied values, run `python code/reliability.py --figures-only`. The default command fits the city models and repeats the calendar-year bootstrap. The quarterly and annual entries also accept `--figures-only`. The policy association and regional inference entries accept `--tables-only` to render their published tables directly.

The conversion analysis uses R and the `survival` package for the Cox models with Efron ties. To re-estimate the annual policy associations and the timing diagnostics in Tables S18 and S19, run `python code/policy_association.py`. The policy entry draws Webb bootstrap weights with NumPy and uses `data.table`, `did` and `didimputation` for the staggered estimates in R. Make `Rscript` available on the system path to run these analyses.
`code/_policy_bootstrap.R` uses the `stats` and `utils` packages included with R. `code/_policy_timing.R` loads the three add-on packages listed above.

## Inputs

The annual and quarterly panels retain the registry rows, including missing observations and observed zeros. For each city and period, `Q` is recorded activity, `E` is cumulative facility exposure summed across compatible weeks and `W` is the number of compatible weeks. The period measures are activity `A = Q/W`, facilities `N = E/W` and intensity `I = Q/E`. Facility units retain the definition used by the operator’s source archive.

The unsuffixed measures use the original facility series. The suffixes `_A` and `_B` identify the series that remove batch-registration increments and all flagged increments, respectively. The suffixes `_R05` and `_R10` identify the series with 5% and 10% annual retirement, respectively. The panels contain the weather and pandemic-response controls used in the models.

The policy regressions use the 325 city-years in `data/policy_model_input.csv`. For dated information and supervision requirements, exposure begins in the year after the first recorded requirement. The coverage and timing fields identify eligible comparison cities. Network age is the observation year minus the first year in which the city's annual sum of the source field `Total` was positive.

`data/city_attributes.csv` supplies city groupings, locations and the dates of facility entry and recorded activity. Population and GDP groupings use 2020 population and 2019 GDP per capita. Missing GDP values are preserved. The map geometry is in `data/city_boundaries.geojson`.

### Data sources

- Charging measures and city boundaries come from the source archive deposited by Ma, Qiu, Wang, Pan, Guo, Gu and Li. The source article describes the operator’s recording system and its coverage. [Source data](https://doi.org/10.5281/zenodo.15564121) · [Source article](https://doi.org/10.1038/s44284-026-00395-2)
- Policy document identifiers, jurisdictions and dates follow Zhao and Zhao’s energy-transition policy corpus. Access to full documents through the publisher or PKULaw is subject to the original provider’s terms. [Corpus](https://doi.org/10.6084/m9.figshare.32182515.v1) · [Corpus article](https://doi.org/10.1038/s41597-026-08370-1)
- Temperature, precipitation, wind and humidity are based on NASA POWER daily observations at the grid points assigned to each city. Provincial pandemic-response measures come from the Oxford COVID-19 Government Response Tracker. [NASA POWER](https://power.larc.nasa.gov/docs/services/api/temporal/daily/) · [OxCGRT dataset](https://github.com/OxCGRT/covid-policy-dataset/tree/e7f66ee39654293b5c068efd2f195bd591dc27f6)
- City population in 2020 and GDP per capita in 2019 draw on the CNKI China City Statistical Database, the Seventh National Population Census, city statistical bulletins and provincial statistical yearbooks. The published analysis uses the specified reference year for each measure.

## Policy coding and access

The clause table covers 466 retained clauses from 207 documents in 88 cities. Each row identifies the clause, document, city, year, archive file and source line range. Two clauses have missing line ranges. Each rule set supplies the four post-construction functions and the two broader responsibility flags used in Table 6. The first rule set’s labels incorporate corrections made by the authors after checking the original clauses.

`python code/policy_coding.py` computes agreement and city coverage from the published labels. Readers with their own policy corpus can use the first rule's `candidate` command to screen clauses for contextual review. Its `project` command converts reviewed clause attributes, document metadata and numeric conditions to binary labels. The rule file lists the CSV columns for both commands. The second rule uses a CSV with `clause_id`, `policy_title` and the clause `text`. [First rule and input fields](policy_coding/rulebook_definition.json) · [Second rule](policy_coding/keyword_definition.json)

```sh
python policy_coding/run_rule_set_1.py candidate --input local/clauses.csv --output output/candidates.csv
python policy_coding/run_rule_set_1.py project --documents local/documents.csv --attributes local/attributes.csv --numeric-conditions local/numeric_conditions.csv --output output/labels_rulebook.csv
python policy_coding/run_rule_set_2.py --input local/keyword_input.csv --output output/labels_keywords.csv
```

The repository excludes original city-week records, confidential operator data and policy texts. For Table S11, the CSV follows the eight examples in their published order. Three rows have a verified clause identifier. The other five identifiers are missing. Readers with access to the policy corpus can use the identifiers to find document and line references in the clause table.

## Figures and tables

The index is also available in machine-readable form. [Figure and table map](figure_table_map.csv)

| Item | Topic | Data | Python entry |
| --- | --- | --- | --- |
| Figure 1 | Research framework | Author-drawn schematic | — |
| Table 1 | Measures and descriptive statistics, city-years 2016–2023 | [table01.csv](data/tables/table01.csv) | [coverage.py](code/coverage.py) |
| Figure 2 | Coverage of the operator network, 2016–2023 | [fig02](data/figures/fig02/) | [coverage.py](code/coverage.py) |
| Figure 3 | Facility registration and the five facility series | [fig03](data/figures/fig03/) | [growth_windows.py](code/growth_windows.py) |
| Table 2 | Facility and activity growth in fixed common-city windows | [table02.csv](data/tables/table02.csv) | [growth_windows.py](code/growth_windows.py) |
| Figure 4 | Growth in fixed common-city windows, original series | [fig04](data/figures/fig04/) | [growth_windows.py](code/growth_windows.py) |
| Figure 5 | Change in facility-weighted network intensity by window (%) | [fig05](data/figures/fig05/) | [growth_windows.py](code/growth_windows.py) |
| Figure 6 | Cumulative quarterly elasticity after a facility change | [fig06](data/figures/fig06/) | [quarterly.py](code/quarterly.py) |
| Table 3 | Facility–activity elasticity across specifications and facility measures | [table03.csv](data/tables/table03.csv) | [annual.py](code/annual.py), [quarterly.py](code/quarterly.py), [regional_models.py](code/regional_models.py) |
| Figure 7 | Activity–facility elasticity by city type | [fig07](data/figures/fig07/) | [city_types.py](code/city_types.py) |
| Table 4 | Coverage and facility scale by recorded activity state, 2022–2023 | [table04.csv](data/tables/table04.csv) | [coverage.py](code/coverage.py) |
| Figure 8 | From facility coverage to recorded activity | [fig08](data/figures/fig08/) | [conversion.py](code/conversion.py) |
| Figure 9 | City growth trajectories and their persistence | [fig09](data/figures/fig09/) | [growth_windows.py](code/growth_windows.py) |
| Figure 10 | Reliability of city-level elasticities | [fig10](data/figures/fig10/) | [reliability.py](code/reliability.py) |
| Table 5 | Decomposition of the change in network intensity by facility series | [table05.csv](data/tables/table05.csv) | [decomposition.py](code/decomposition.py) |
| Figure 11 | City contributions to the change in network intensity | [fig11](data/figures/fig11/) | [decomposition.py](code/decomposition.py) |
| Figure 12 | Intensity change by city and region, 2022–2023 | [fig12](data/figures/fig12/) | [decomposition.py](code/decomposition.py) |
| Table 6 | Operating responsibilities in local policy texts | [table06.csv](data/tables/table06.csv) | [policy_coding.py](code/policy_coding.py) |
| Table S1 | Data sources | [tableS01.csv](data/tables/tableS01.csv) | [study_measures.py](code/study_measures.py) |
| Table S2 | Variable definitions | [tableS02.csv](data/tables/tableS02.csv) | [study_measures.py](code/study_measures.py) |
| Table S3 | Analysis samples | [tableS03.csv](data/tables/tableS03.csv) | [coverage.py](code/coverage.py) |
| Table S4 | Flagged facility increments | [tableS04.csv](data/tables/tableS04.csv) | [growth_windows.py](code/growth_windows.py) |
| Table S5 | Alternative facility series | [tableS05.csv](data/tables/tableS05.csv) | [growth_windows.py](code/growth_windows.py) |
| Table S6 | Recorded-week components of the change in city log intensity | [tableS06.csv](data/tables/tableS06.csv) | [growth_windows.py](code/growth_windows.py) |
| Table S7 | Growth-category transitions of the same cities | [tableS07.csv](data/tables/tableS07.csv) | [growth_windows.py](code/growth_windows.py) |
| Table S8 | City contributions to network intensity | [tableS08.csv](data/tables/tableS08.csv) | [decomposition.py](code/decomposition.py) |
| Table S9 | Policy cities in the charging samples | [tableS09.csv](data/tables/tableS09.csv) | [policy_coding.py](code/policy_coding.py) |
| Table S10 | Policy functions and responsibility flags | [tableS10.csv](data/tables/tableS10.csv) | [policy_coding.py](code/policy_coding.py) |
| Table S11 | Examples of coded provisions | [tableS11.csv](data/tables/tableS11.csv) (identifiers only) | [policy_coding.py](code/policy_coding.py) |
| Table S12 | Government documents cited | [tableS12.csv](data/tables/tableS12.csv) | [policy_coding.py](code/policy_coding.py) |
| Table S13 | Annual facility–activity estimates | [tableS13.csv](data/tables/tableS13.csv) | [annual.py](code/annual.py) |
| Figure S1 | Local elasticity by facility scale. (a) PPML. (b) Log-OLS | [figS01](data/figures/figS01/) | [annual.py](code/annual.py) |
| Table S14 | Annual PPML checks by province and region | [tableS14.csv](data/tables/tableS14.csv) | [regional_models.py](code/regional_models.py) |
| Table S15 | Clustered and wild-bootstrap inference | [tableS15.csv](data/tables/tableS15.csv) | [regional_models.py](code/regional_models.py) |
| Table S16 | Quarterly cumulative facility–activity elasticities | [tableS16.csv](data/tables/tableS16.csv) | [quarterly.py](code/quarterly.py) |
| Table S17 | Quarterly PPML checks for weather, province and region | [tableS17.csv](data/tables/tableS17.csv) | [regional_models.py](code/regional_models.py) |
| Table S18 | Annual policy associations | [tableS18.csv](data/tables/tableS18.csv) | [policy_association.py](code/policy_association.py) |
| Table S19 | Timing diagnostics for responsibility R | [tableS19.csv](data/tables/tableS19.csv) | [policy_association.py](code/policy_association.py) |
| Table S20 | Tercile cut points computed on the 104-city annual sample | [tableS20.csv](data/tables/tableS20.csv) | [city_types.py](code/city_types.py) |
| Table S21 | Group elasticities, overall tests and group contrasts (model M1, original series) | [tableS21.csv](data/tables/tableS21.csv) | [city_types.py](code/city_types.py) |
| Table S22 | Group contrasts across the five facility series | [tableS22.csv](data/tables/tableS22.csv) | [city_types.py](code/city_types.py) |
| Table S23 | Group elasticities and unadjusted Wald p values across specifications | [tableS23.csv](data/tables/tableS23.csv) | [city_types.py](code/city_types.py) |
| Table S24 | Conversion counts by group, 2016–2023 | [tableS24.csv](data/tables/tableS24.csv) | [conversion.py](code/conversion.py) |
| Table S25 | Hazard ratios of conversion from facility entry to first recorded activity | [tableS25.csv](data/tables/tableS25.csv) | [conversion.py](code/conversion.py) |
| Table S26 | Hazard ratios in the check models (discrete-time cloglog) | [tableS26.csv](data/tables/tableS26.csv) | [conversion.py](code/conversion.py) |
| Table S27 | Reliability of city elasticities by window length | [tableS27.csv](data/tables/tableS27.csv) | [reliability.py](code/reliability.py) |
| Table S28 | Global Moran's I with 999 permutations | [tableS28.csv](data/tables/tableS28.csv) | [spatial.py](code/spatial.py) |
| Table S29 | Spatial lag of facilities (SLX) in the pooled PPML models | [tableS29.csv](data/tables/tableS29.csv) | [spatial.py](code/spatial.py) |
| Table S30 | Conley and city-clustered inference for the annual pooled elasticity | [tableS30.csv](data/tables/tableS30.csv) | [spatial.py](code/spatial.py) |
| Table S31 | Stacked event study: log intensity relative to comparison cities | [tableS31.csv](data/tables/tableS31.csv) | [event_study.py](code/event_study.py) |
| Table S32 | Pre-event coefficients and joint tests | [tableS32.csv](data/tables/tableS32.csv) | [event_study.py](code/event_study.py) |

## Reuse

The MIT License applies to the original code. Original documentation, figure data and tabulated research results are available under CC BY 4.0. Third-party materials retain their source terms. Please cite this software release and the original sources used in your analysis. [License](LICENSE) · [Citation metadata](CITATION.cff)
