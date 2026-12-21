<div align="center">

# Planets Of Interest
### Gaia + Roman Dataset Analysis

Finding likely new habitable-zone planets in Gaia DR4, and mapping star formation in Roman's first image of Carina.

[Results](#results) | [Regions](#regions-of-interest) | [Method](#method) | [Layout](#repository-layout) | [Ranked list](results/planets/final_ranked_hz_planets.csv)

<img src="docs/hero.jpg" width="100%">

<sub>Roman WFI first-light mosaic of the Carina Nebula complex (Gum 31, NGC 3324, NGC 3293). Boxes are the 16 regions of interest.</sub>

</div>

## Goal

Rank the habitable-zone planets that Gaia DR4 has just revealed, from likely to unlikely, using every public dataset that can test them. Classify and map the young stars in Roman's Carina image.

## What's here

- **Planet catalogue:** 9,581 Gaia DR4 companions, cross-checked against 20+ archives.
- **Habitable zone:** a conservative zone with a ±20% margin. 304 candidates survive.
- **Verification:** archival radial velocities, Gaia's own velocities, accelerations, dark-companion tests and microlensing.
- **Probabilities:** P(planet / brown dwarf / star / false signal) for every object.
- **Ranked list:** the most likely new planets to the least likely, each with a circled finder image.
- **Roman image:** 2.1 M sources classified, with extinction and young-star maps and 16 labelled regions.

## Results

<img src="docs/funnel.png" width="70%">

<sub>From 9,581 Gaia wobbles to 10 likely new habitable-zone planets.</sub>

<img src="docs/rv_check.png" width="40%"> <img src="docs/habitable_zone.png" width="55%">

<sub>**Left:** decades-old radial velocities show the wobble Gaia predicts for known planets, so the Gaia orbits are trustworthy. **Right:** candidates (blue, darker = more likely) mostly receive about half of Earth's sunlight, near the cool edge of the habitable zone.</sub>

<img src="docs/probabilities.png" width="62%">

<sub>Top 15 by probability of being a new habitable-zone planet. The remaining doubt is mostly "false signal": none of them has been observed by anyone else yet.</sub>

<img src="docs/finders.jpg" width="100%">

<sub>Top 12 host stars, circled (DSS2, 6′ wide).</sub>

| # | Candidate | P(planet) | Mass (M<sub>J</sub>) | Orbit (d) | Dist (pc) | What helps |
|---|---|---|---|---|---|---|
| 1 | Gaia-ASOI-03055 | 0.89 | 6.8–9.0 | 582 | 62 | Gaia RVs rule out a star; whole orbit in the zone |
| 2 | Gaia-ASOI-04457 | 0.89 | 4.8–6.5 | 1029 | 139 | no luminous companion; Gaia strict sample |
| 3 | Gaia-ASOI-00431 | 0.89 | 5.8–8.0 | 751 | 193 | no luminous companion; Gaia strict sample |
| 4 | Gaia-ASOI-00529 | 0.94 | 6.9–9.9 | 461 | 127 | Gaia gold sample; orbit partly in the optimistic zone |
| 5 | Gaia-ASOI-06896 | 0.78 | 4.0–5.9 | 642 | 171 | Gaia RVs rule out a star |
| 6 | Gaia-ASOI-00996 | 0.78 | 3.8–5.6 | 533 | 106 | no luminous companion |
| 7 | Gaia-ASOI-06889 | 0.78 | 3.9–5.6 | 385 | 171 | no luminous companion |
| 8 | Gaia-ASOI-04140 | 0.78 | 7.4–10.6 | 286 | 202 | no luminous companion |
| 9 | Gaia-ASOI-04955 | 0.72 | 7.7–11.1 | 492 | 299 | Gaia orbit only |
| 10 | Gaia-ASOI-06895 | 0.67 | 3.0–1111 | 798 | 98 | Gaia RVs rule out a star; mass still open |

<sub>Full list of 293 in [`final_ranked_hz_planets.csv`](results/planets/final_ranked_hz_planets.csv), with a circled finder for each in [`docs/finders/`](docs/finders). All are gas giants, so habitability would rest on their moons. Confirmation needs precise radial velocities: the predicted wobble is 100–330 m/s.</sub>

<img src="docs/sky.png" width="60%">

<sub>The candidates (blue) lie across the whole sky; only Gaia's grey stars fall inside the Roman field. None of the habitable-zone planets is in the Roman image.</sub>

## Regions of interest

<img src="docs/regions.jpg" width="100%">

<sub>Close-ups from the Roman image, numbered as on the overview; all 16 are in [`docs/regions/`](docs/regions). 7, 12 and 14 have no catalogue entry and are candidate new objects.</sub>

| # | Region | Why it matters |
|---|---|---|
| 1 | NGC 3324 | ionizing cluster; Roman reaches below the Chandra limit |
| 2 | Cosmic Cliffs edge | disk-bearing stars pile up behind the ionization front |
| 3 | G286.21 protocluster | most embedded group, with no X-ray stars yet |
| 4 | G286.234 HII region | embedded group not catalogued |
| 5 | Fan nebula G286.124 | embedded group |
| 6 | ATLASGAL 4700 | mixed young population, so star formation is spread in age |
| 7 | **Knotty jet** | **candidate new Herbig-Haro outflow** |
| 8 | Dark dust braid | highest extinction in the field |
| 9 | NGC 3293 | older cluster, no disks |
| 10 | St 21 | planetary nebula, shell resolved |
| 11 | Background spiral | galaxy seen through the Milky Way |
| 12 | **Edge-on galaxy?** | **not in NED** |
| 13 | **Cometary nebula** | **not in NED** |
| 14 | **Evaporating globule?** | **not in NED** |
| 15 | DC 5 | loose cluster |
| 16 | Gaia-ASOI-05556 | the Gaia wobble star in the image; too cold for a habitable zone |

## Method

<img src="docs/method.png" width="100%">

- **Roman:** detect sources, then train a classifier on stars that 2MASS, Gaia, Chandra and Herschel have already labelled. Map extinction and young stars, then label the regions.
- **Planets:** start from Gaia DR4 orbits and cross-check each against radial-velocity archives and catalogues. Place each orbit against the habitable zone (Kopparapu 2014, ±20%). Test it again with archival RVs, Gaia's own RVs, proper-motion changes and the light from any companion. Combine the evidence with Bayes' rule into P(planet), then rank by P(planet) × P(the orbit stays habitable).

## Repository layout

```
poi/                 shared helpers: image WCS, cut-outs, catalogue matching, VizieR access
roman/               Roman Carina image
  1_image/             WCS, tiling, source detection, features
  2_catalogs/          2MASS / Gaia / Chandra / Herschel labels
  3_classify/          classifier + calibration
  4_maps/              extinction & young-star maps, groups, labelled regions
  5_calibrated/        calibrated (L2) photometry + Gaia DR4 check
planets/             Gaia DR4 planets
  1_catalog/           DR4 orbits -> planet candidates
  2_confirm/           cross-check against archives, habitable zone
  3_habitable/         conditions for life, conservative-zone catalogue
  4_verify/            archival RVs, accelerations, dark companions, microlensing
  5_rank/              P(planet), ranked list, finders
results/             catalogues (CSV / JSON) and detailed notes
docs/                README figures (readme_figs.py)
```

```bash
pip install -e .                    # installs the poi helpers
python planets/5_rank/infer.py      # run any step from the repo root
```

<sub>Inside each folder, run `fetch_*.py` first, then the other scripts. Large inputs are not in the repo: put the Roman composite TIFF in `data/`; `dl_roman.py` and the `fetch_*` scripts download the rest. Full notes are in [`results/README.md`](results/README.md).</sub>
