<div align="center">

# Planets Of Interest
### Gaia + Roman Dataset Analysis

Finding likely new habitable-zone planets in Gaia DR4, and mapping star formation in Roman's first image of Carina.

[Results](#results) | [Regions](#regions-of-interest) | [Method](#method) | [Layout](#repository-layout) | [Datasets](#datasets) | [Ranked list](results/planets/final_ranked_hz_planets.csv)

<img src="docs/hero.jpg" width="100%">

<sub>Roman WFI first-light mosaic of the Carina Nebula complex (Gum 31, NGC 3324, NGC 3293). Boxes are the 16 regions of interest.</sub>

</div>

## Overview

Gaia's fourth data release measures the tiny orbital wobble of thousands of nearby stars, revealing giant planets that no other survey has seen. Many of these companions orbit in their star's habitable zone, but each is a single, unconfirmed detection that could also be a brown dwarf, a faint stellar companion or an artefact. This repository presents a pipeline that ranks these candidates by how likely they are to be real, new habitable-zone planets. It cross-checks every Gaia orbit against more than 20 public archives, places it against a conservative habitable zone, tests it again with archival radial velocities, accelerations and companion light, and combines the evidence with Bayes' rule into a probability for each hypothesis. Applied to 9,581 Gaia DR4 companions, the pipeline narrows them to 293 unconfirmed habitable-zone candidates, with 10 likely and an expected 54 real planets among them. The same tools classify 2.1 million sources in Roman's first image of the Carina Nebula and map its dust, young stars and 16 regions of interest.

## What's here

- **Planet catalogue:** 9,581 Gaia DR4 companions, cross-checked against 20+ archives.
- **Habitable zone:** a conservative zone with a ±20% margin. 304 candidates survive.
- **Verification:** archival radial velocities, Gaia's velocities, accelerations, dark-companion tests and microlensing.
- **Probabilities:** P(planet / brown dwarf / star / false signal) for every object.
- **Ranked list:** the most likely new planets to the least likely, each with a circled finder image.
- **Roman image:** 2.1 M sources classified, with extinction and young-star maps and 16 labelled regions.

## Results

<img src="docs/fig_candidates.png" width="100%">

<sub>**From Gaia orbits to ranked candidates.** **a**, Selection: 9,581 companions narrow to 10 with P > 0.6. **b**, Posterior class probabilities for the top 20; the black tick is the ranking score, P(planet) × P(orbit stays habitable), with the Gaia mass range on the right. Most remaining doubt is "false signal", because no other instrument has observed these stars yet. **c**, Scores for all 293 candidates; summing them predicts about 54 real habitable-zone planets.</sub>

<img src="docs/fig_validation.png" width="100%">

<sub>**Where the candidates sit, and why the Gaia orbits can be trusted.** **a**, Candidates (blue, larger and darker = more likely) against the conservative and optimistic habitable zones. Most receive about half of Earth's sunlight, near the cool edge. **b**, For known planets, the radial-velocity wobble fitted to decades of Keck, Lick and HARPS data matches the wobble predicted from the Gaia orbit (14 of 19 within ±30%). One HARPS fit lies off scale.</sub>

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

<sub>A real example of each stage. **a**, Roman: detected sources in the Cosmic Cliffs, the same stars by class, the dust map with young-star clusters outlined, and the labelled regions. **b**, Gaia: (1) an unseen planet makes its star's path across the sky wobble, drawn here from candidate #1's real orbit with the wobble exaggerated; (2) what other surveys say about the 4,665 candidates, one square per 25; (3) candidates against the habitable zone (★ = Earth); (4) archival Keck velocities matching Gaia's prediction for 109 Psc b; (5) Bayes' rule for candidate #10: its Gaia mass range alone favours a star, but Gaia's own velocities cap the mass below 42 M<sub>J</sub> and no bright twin is seen, so P(planet) rises from 0.27 to 0.67; (6) candidate #1 circled on the sky.</sub>

- **Roman:** detect sources, then train a classifier on stars that 2MASS, Gaia, Chandra and Herschel have already labelled. Map dust and young stars, then label the regions.
- **Planets:** start from Gaia DR4 orbits, cross-check them against other surveys, keep those in the conservative habitable zone, then test them again with archival RVs, Gaia's own RVs, accelerations and companion light. Bayes' rule turns the evidence into P(planet); the ranking is P(planet) × P(the orbit stays habitable).

**Conservative habitable zone.** Starlight where liquid water stays stable on an Earth-like planet (Kopparapu et al. 2014): from the runaway-greenhouse edge (inner) to the maximum-greenhouse edge (outer). Each planet's light is averaged over its eccentric orbit, using the star's Gaia luminosity and temperature. A candidate counts only if it stays inside after a ±20% change in starlight, and its star is not hotter than 7,200 K or evolved (log g < 3.9). The optimistic zone (recent Venus to early Mars) is reported but not ranked.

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
docs/                README figures (paper_figs.py, method_figure.py, readme_figs.py)
```

```bash
pip install -e .                    # installs the poi helpers
python planets/5_rank/infer.py      # run any step from the repo root
```

<sub>Inside each folder, run `fetch_*.py` first, then the other scripts. Large inputs are not in the repo: put the Roman composite TIFF in `data/`; `dl_roman.py` and the `fetch_*` scripts download the rest. Full notes are in [`results/README.md`](results/README.md).</sub>

## Datasets

| Dataset | Used for |
|---|---|
| [Roman WFI first-light Carina image](https://science.nasa.gov/mission/roman-space-telescope/) and calibrated L2 frames ([MAST](https://mast.stsci.edu)) | the image, photometry |
| [Gaia DR3 & DR4](https://gea.esac.esa.int/archive/) | star properties; DR4 orbits are the planet candidates |
| [2MASS](https://vizier.cfa.harvard.edu/viz-bin/VizieR?-source=II/246), [AllWISE](https://vizier.cfa.harvard.edu/viz-bin/VizieR?-source=II/328), [VISTA Carina](https://vizier.cfa.harvard.edu/viz-bin/VizieR?-source=J/A+A/572/A116) | infrared colours, classifier labels |
| Chandra [CCCP](https://vizier.cfa.harvard.edu/viz-bin/VizieR?-source=J/ApJS/194/2), [Gum 31](https://vizier.cfa.harvard.edu/viz-bin/VizieR?-source=J/A+A/564/A120), [NGC 3293](https://vizier.cfa.harvard.edu/viz-bin/VizieR?-source=J/A+A/605/A85); [Pan-Carina YSOs](https://vizier.cfa.harvard.edu/viz-bin/VizieR?-source=J/ApJS/194/14); [Herschel](https://vizier.cfa.harvard.edu/viz-bin/VizieR?-source=J/A+A/549/A67) | young-star and protostar labels |
| Carina literature catalogues: [clusters](https://vizier.cfa.harvard.edu/viz-bin/VizieR?-source=J/A+A/640/A1), [ATLASGAL](https://vizier.cfa.harvard.edu/viz-bin/VizieR?-source=J/A+A/568/A41), [WISE HII](https://vizier.cfa.harvard.edu/viz-bin/VizieR?-source=J/ApJS/212/1), [HH jets](https://vizier.cfa.harvard.edu/viz-bin/VizieR?-source=J/MNRAS/405/1153), [dark clouds](https://vizier.cfa.harvard.edu/viz-bin/VizieR?-source=J/PASJ/57/S1), [NED](https://ned.ipac.caltech.edu) | naming regions, spotting new ones |
| [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu), [exoplanet.eu](https://exoplanet.eu), [SIMBAD](https://simbad.cfa.harvard.edu), [PHL Habitable Worlds](https://phl.upr.edu/hwc) | known planets, who else found them |
| Archival RVs: [Keck HIRES](https://vizier.cfa.harvard.edu/viz-bin/VizieR?-source=J/AJ/153/208), [Lick](https://vizier.cfa.harvard.edu/viz-bin/VizieR?-source=J/ApJS/210/5), [HARPS RVBank](https://vizier.cfa.harvard.edu/viz-bin/VizieR?-source=J/A+A/636/A74), [California Legacy Survey](https://vizier.cfa.harvard.edu/viz-bin/VizieR?-source=J/ApJS/255/8), [LAMOST](https://www.lamost.org); spectra in [ESO](https://archive.eso.org) and [KOA](https://koa.ipac.caltech.edu) | is the predicted wobble there? |
| Hipparcos–Gaia accelerations: [Brandt 2021](https://vizier.cfa.harvard.edu/viz-bin/VizieR?-source=J/ApJS/254/42), [Kervella 2022](https://vizier.cfa.harvard.edu/viz-bin/VizieR?-source=J/A+A/657/A7) | long-term pull on the star |
| Binaries: [SB9](https://vizier.cfa.harvard.edu/viz-bin/VizieR?-source=B/sb9), [WDS](https://vizier.cfa.harvard.edu/viz-bin/VizieR?-source=B/wds), [Multiple Star Catalog](https://vizier.cfa.harvard.edu/viz-bin/VizieR?-source=J/ApJS/235/6), [TESS eclipsing binaries](https://vizier.cfa.harvard.edu/viz-bin/VizieR?-source=J/ApJS/258/16) | ruling out stellar companions |
| [HEASARC](https://heasarc.gsfc.nasa.gov) X-ray, [IRSA](https://irsa.ipac.caltech.edu) AllWISE, [MAST](https://mast.stsci.edu) GALEX | star activity, dust, UV |
| [Klüter 2022 microlensing predictions](https://vizier.cfa.harvard.edu/viz-bin/VizieR?-source=J/AJ/163/176) | future lensing events |
| [DSS2 via SkyView](https://skyview.gsfc.nasa.gov) | finder images |
