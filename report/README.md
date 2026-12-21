# Roman Carina Nebula Complex (Gum 31 / NGC 3324 / NGC 3293): source classification and region survey

The image is the Nancy Grace Roman WFI first-light mosaic, proposal 1059, observed 2026-10-23 and released 2026-12-07. It is 45680 × 28406 px at 0.11″/px. Channel mapping: blue = F062+F087, green = F106+F129, red = F158+F184+F213. The analysis uses the public 8-bit print TIF (`~/Pictures/roman-carina-nebula/`). Its embedded AVM metadata gives the WCS, which matches 2MASS to 0.1″ with 0.06″ scatter. The code is in `~/Projects/roman-carina/`.

## 1. What was already known, and the gaps

The NASA, ESA and STScI releases describe the mosaic as follows:
- three pointings taken in about 9 h, with more than 2 M stars;
- Gum 31 carved by NGC 3324;
- NGC 3293, the Little Jewel Box;
- the Cosmic Cliffs given wide-field context.

The six NASA close-ups have no coordinates or names. They show a jet in a dust braid, a background galaxy, a distant planetary nebula, a cavity sculpted by new stars, NGC 3293, and the lower part of Gum 31. As of 2026-12-19 no paper had analysed these data.

The calibrated per-exposure L2 files for proposal 1059 are public in MAST: 2593 `_cal.asdf` files, about 550 GB, in 8 filters. No L3 mosaic exists yet.

Gaps in prior work on this field:
- **No sub-arcsecond census of young stars across the whole field.** Chandra covers two fields (Gum 31 and NGC 3293), JWST covers a strip of the Cosmic Cliffs, and Herschel and WISE only reach 6–36″.
- **No arcsecond-scale extinction map.**
- **No member lists** for the compact HII regions and dust clumps.
- **No full-field search** for galaxies behind the plane.
- **HH objects and jets** are catalogued only around NGC 3324.
- **The NASA highlights are not identified.**

## 2. The classifier (trained on real survey data)

There are 2,079,275 detections. Their features come from saturation-robust stamps:
- colours of the unsaturated star wings;
- radial profiles in each channel;
- isophotal sizes;
- local nebula colour and brightness;
- local stellar density.

The labels come from cross-matched catalogues:

| Stage | Label source | Held-out performance (5-fold, spatial blocks) |
|---|---|---|
| A. NIR photometry | 2MASS (NASA/IPAC) for Ks<12.5, VISTA Carina survey for fainter stars | Ks ±0.13 mag; J−Ks ±0.096 (±0.06 at Ks 14–16); H−Ks ±0.067 |
| B. Teff, A0, log g | Gaia DR3 GSP-Phot, plus Gaia-ESO spectroscopy and VPHAS+ for hot stars | log Teff ±0.040 dex (about 9%); A0 ±0.40 mag; log g ±0.16 dex |
| C. Stellar type (6 classes) | Chandra X-ray young stars (Preibisch+2014, 2017), Herschel protostars, WISE and NIR infrared excess, OB catalogues, Gaia foreground and background stars, representative field stars | Field F1 0.92, background giant 0.82, foreground 0.65. Rare classes: precision of the top-ranked candidates is PMS 94% (top 100), YSO 84% (top 50) and OB 54% (top 50), about 50× above the base rate |

Honest limits:
- From an 8-bit stretched composite, young stars and OB stars **cannot be separated from field stars star by star**; their recall is about 0.1–0.2. The classifier works as a ranking and mapping tool.
- Hot stars come out too cool by about 0.17 dex, because near-infrared colours of hot stars carry almost no temperature information.
- Predictions are trustworthy only for Ks < 16 and outside bright-star halos. That subset is flagged `reliable` (113k stars). The median detection is at Ks ≈ 18.5, beyond where the labels reach.
- Bugs found and fixed along the way, which affect any reuse:
  - masked catalogue values had been read as fill values instead of missing;
  - the first model ran without a representative field-star class, which made about 20% of stars look like YSOs;
  - halo detections around bright stars had formed fake clusters, now removed with a 2MASS-based mask.

## 3. Results

- **`maps_overview.png`:** line-of-sight extinction (NICE method on background stars at 30″), YSO-candidate density, near-infrared excess fraction, nebular brightness, and 7 unsupervised region types.
- **`young_groups.json`:** DBSCAN groups of high-confidence young candidates. All 16 coincide with known star-formation tracers: ATLASGAL clumps, Herschel protostars, WISE HII regions, NGC 3324 and DC 5. This is an independent check that the classifier finds real star formation. Roman supplies the resolved near-infrared stellar content these clumps lacked.
- **`overview_annotated.jpg`** plus **`regions/01–15`**: labelled screenshots with statistics and descriptions. In the panels, red circles are YSO candidates, cyan are young or X-ray-type candidates, yellow are OB candidates, and green are catalogue objects.

| # | Region | Status |
|---|---|---|
| 1 | NGC 3324 (ionizing cluster) | known; Roman depth reaches below the Chandra limit |
| 2 | Gum 31 west rim and Cosmic Cliffs pillars | known; candidate disk-bearing stars pile up just behind the ionization front |
| 3 | G286.21+0.17 protocluster | known clump; 117 YSO candidates, no X-ray-type stars, the most embedded group |
| 4 | Compact HII G286.234+00.253 | HII region known; **embedded group not catalogued** |
| 5 | Fan nebula G286.124−00.061 | 2MASX source = this nebula; embedded group |
| 6 | ATLASGAL 4700, east rim | mixed disk and disk-less population, which suggests an age spread |
| 7 | **Knotty jet in the dust braid** | **no HH object in NED**; probably NASA's "jets" close-up; candidate new HH flow |
| 8 | Western dark dust braid | highest extinction; first arcsecond-scale map |
| 9 | NGC 3293 | older cluster with no disk candidates, cleanly separated from the young groups |
| 10 | St 21 | known planetary nebula, resolved shell; probably NASA's "planetary nebula" close-up |
| 11 | SMGPS-HI J103659−591113 | known HI galaxy, resolved by Roman; probably NASA's "background galaxy" close-up |
| 12 | **Edge-on galaxy candidate** 158.9144 −58.0255 | **not in NED** |
| 13 | **Cometary nebula** 159.2489 −58.4099 | **not in NED** |
| 14 | **Globule inside the Gum 31 cavity** 159.4249 −58.7561 | **not in NED**; candidate evaporating gas globule |
| 15 | DC 5 | known loose cluster |

The "not in NED" checks used a 9″ radius. SIMBAD (CDS) was offline during this work, so items 7 and 12–14 are candidates and should be checked against SIMBAD before anyone claims them as new. The matches between NASA's close-ups and items 7, 10 and 11 are inferences from morphology, not confirmed by NASA.

## 4. Calibrated Roman data (L2) — Dec 20 2026

Downloaded from MAST (proposal 1059): one WFI detector (WFI05, 7.5′ × 7.5′) in all 8 filters at two pointings, NGC 3293 and NGC 3324/Gum 31 (16 `_cal.asdf` files, 3.2 GB, in `../l2/`).

**Photometry** (`l2phot.py`):
- Peak-finding detection, because isophotal detection merges stars in the nebula. This gives about 39k stars per band.
- 2.5 px apertures with an aperture correction from bright isolated stars, giving AB magnitudes.
- Stars whose cores are flagged DO_NOT_USE are measured from the PSF wings instead. The offset of each wing annulus was calibrated against 2MASS (`calib_wing.py`). Wing magnitudes exist only in F129, F158 and F213; the other bands are left empty for those stars.
- Against VISTA and 2MASS the magnitudes agree to about 0.03–0.10 mag at Ks 10–16. The composite image saturates at Ks ≈ 15; the calibrated ramps stay linear down to Ks ≈ 10.

**Classifier** (`train_l2.py`). Labels follow the same definitions as section 2 and are compared on the same stars with 5-fold spatial CV. Field stars are now every eligible star on the two detectors, not a 3% subsample. Predictions are reliable only for F213 < 18.5, the range every class covers (5,587 stars).

| Same stars, spatial CV | Roman 8-band | + Gaia DR4 astrometry | Composite model |
|---|---|---|---|
| young PMS F1 | 0.42 | **0.55** | 0.18 |
| YSO (IR excess) F1 | **0.36** | 0.27 | 0.19 |
| OB F1 | 0.15 | 0.33 | 0.33 |
| top-50 PMS precision | 0.64 | **0.86** | 0.48 |
| top-25 YSO precision | **0.52** | 0.44 | 0.28 |
| detector-to-detector transfer (macro F1) | 0.25–0.35 | 0.36–0.38 | – |
| log Teff σ (vs Gaia) / hot-star bias vs spectroscopy | 0.051 / −0.19 dex | 0.047 / −0.14 dex | 0.040 / −0.17 dex |

Calibrated colours are 2–3× better for young stars. The composite model is still as good for OB stars and better for background giants, of which there are only 4 labels on these detectors. The foreground-dwarf gain with DR4 (F1 0.79) is partly circular, because that label is defined from Gaia parallax.

**Independent check** with Gaia DR4 labels never used in training (`validate_dr4.py`):
- Gaia YSO variables (`vari_yso`): among never-labelled stars, the composite model's top 50 young-star picks are 8% YSO variables, against a 0.13% base rate (60×). The calibrated model's top 200 reliable picks are 4.5% against 0.86% (5×).
- XP Hα emitters: 7% of the composite model's top 100 vs 0.6% (12×).

Panels `regions/L1_ngc3324_calibrated.jpg` and `L2_ngc3293_calibrated.jpg` show the composite next to the calibrated image, with candidates marked.

## 5. Gaia: which archive to use

Gaia **DR4** (66 months of data, released 2 December 2026) is in the **ESA Gaia Archive** (gea.esac.esa.int, TAP). It is the best source:
- The data.nasa.gov page is **DR1** (2016).
- IRSA Gator/TAP carries **DR3** and DR2, not DR4 (checked Dec 20).

DR4 adds the tables used here:
- epoch-based orbits: `nss_two_body_orbit`, `nss_multiple_orbits`, `nss_acceleration_astro`, plus validation tables
- `gaia_exoplanet_candidates` (9,595)
- `nss_masses`
- youth and activity tracers: `ap_emission`, `ap_xp` Hα, `vari_yso`
- hot-star parameters: `ap_hot`

The archive was overloaded during this work (anonymous jobs capped at 60 s), so `fetch_dr4b.py` pulls tables by source_id/HEALPix ranges. DR4 has 424,739 sources in the Roman field.

## 6. Gaia DR4 "wobble" catalogue: planets and multi-companion systems (`planets.py`, `planets/`)

**All-sky.** 9,581 candidate hosts:
- 8,142 astrometric wobble, 1,307 transit, 49 RV, 81 astrometry+RV, 2 astrometry+transit.
- 890 with a firm planetary-mass companion (upper mass limit below 13 M_Jup).
- 1,290 more classed "probable planet" by Gaia (P > 0.5).
- 8,676 not previously known.

Each host gets an `interest_score` and readable `reasons` (`gaia_dr4_planet_systems.csv`).

**Evidence for additional planets.**
- 391 hosts have an orbit plus a long-term acceleration or jerk, meaning a second, outer body on a period longer than the 5.5-year baseline.
- Validation against the NASA Exoplanet Archive: 11 of the 14 known planet hosts carrying this trend (79%) are confirmed multi-planet systems, against 19% of known hosts without it (about 4×). Examples: HR 8799 (4 directly imaged planets), GJ 676 A (4), HD 141399 (4), HD 181433 (3), HD 113337 (2), HD 156279 (2).
- The other trend-carrying hosts are new candidates for multi-planet systems.

**Two-orbit (three-body) solutions.** 1,088 sky-wide (`gaia_dr4_two_companion_systems.csv`). Most are triple stars. The ones in Gaia's strict sample that are also Hill-stable include:
- **4 circumbinary planet candidates**, each a planet-mass body orbiting an inner stellar pair:

| Gaia DR4 source_id | d (pc) | inner pair | outer body |
|---|---|---|---|
| 4826162395835746176 | 35 | 123 M_Jup, P 23 d (M-dwarf host, 3300 K) | 7.3 M_Jup, P 973 d |
| 340894582238975488 | 109 | 0.56 M☉, P 2.7 d | 7.4 M_Jup, P 689 d |
| 743703484570197760 | 142 | 0.25 M☉, P 7.6 d | 11.5 M_Jup, P 1834 d |
| 1990962124772487936 | 177 | 0.22 M☉, P 14 d | 11.1 M_Jup, P 1214 d |

- **19 systems with two substellar companions.** Example: an M dwarf at 28.6 pc (5522433150653547264) with ~48 and ~52 M_Jup companions at 3.9 d and 159 d.
- Short-period astrometric orbits can be scanning-law artefacts, so these need RV follow-up.

**Regions of space** (`regions_3d.json`). These are co-moving groups of candidate hosts, found by DBSCAN in position plus tangential velocity within 500 pc:
- **Sco-Cen / Lower Centaurus–Crux** (about 15 Myr; 4 subgroups, 15 hosts at 114–125 pc moving together within about 1 km/s)
- **Hyades** (4 hosts at 46 pc, including a 1.8–2.4 M_Jup gold-sample planet)
- **IC 2602** (3 hosts at 154 pc)

The young-association hosts are faint M stars whose companion masses are poorly bracketed (about 6–350 M_Jup). That's because the masses rest on main-sequence luminosities, which don't apply to stars this young. Young giant planets are still self-luminous, so these are the best direct-imaging targets in the list.

**Caveats.**
- Grouping is limited by Gaia's selection; it is not a planet-occurrence map.
- One top-ranked 2.7 pc host is UV Ceti / BL Ceti (GJ 65), a known 26-year M-dwarf binary. Its jerk signal is most likely the stellar orbit, and it is flagged in the catalogue.

**In the Roman Carina field.** Only 2 DR4 candidates fall in the field, and both are foreground stars:
- Gaia-ASOI-05556: a K dwarf at 457 pc with a 4.9-year orbit and a 15–715 M_Jup companion, most likely a brown dwarf or super-Jupiter. It is panel `regions/16_gaia_asoi_05556.jpg`.
- A red giant at 714 pc with a ~30 M_Jup brown dwarf. It lies just outside the image.

At Carina's 2.3 kpc, planetary wobbles are far below Gaia's precision. The field is interesting for its stars, not for planets.

## 7. What would help most next

1. **More L2 detectors.** Each pair of detectors is about 1.6 GB. Covering the Gum 31 rim and G286.21+0.17 (the richest YSO clump) would give the calibrated classifier labels across the whole complex.
2. **PSF-fitting photometry** in the nebula, to replace aperture photometry and push the reliable limit fainter than F213 = 18.5.
3. **RV follow-up** of the circumbinary and two-brown-dwarf candidates, and **direct imaging** of the young Sco-Cen hosts.
4. **Spectroscopy or narrow-band imaging** of the jet (item 7) and candidates 12–14. A SIMBAD check of items 7 and 12–14 is still pending.
5. **Proper motions** once Roman's Galactic Plane Survey takes a second epoch.

## 8. Cross-checking the planet candidates, and the habitable zone (`confirm.py`, `hz_plot.py`)

Every one of the 9,581 Gaia DR4 hosts was checked against data that Gaia did not take:

| Check | Source | Matches |
|---|---|---|
| Known planet at the same period | NASA Exoplanet Archive, exoplanet.eu, California Legacy Survey | 147 hosts |
| Transits at the same period | TESS Objects of Interest (NEA `toi`) | 728 hosts near a TOI |
| Long-term pull on the star | Hipparcos–Gaia accelerations: Brandt 2021 (HGCA), Kervella+2022 companion-mass curves | 443 hosts (Hipparcos stars only) |
| RV scatter vs the K the Gaia orbit predicts | HARPS RV database (Trifonov+2020), with phase coverage and eccentricity limits | 105 hosts |
| Repeat of the same orbit | Gaia DR3 NSS (same instrument, so consistency only) | 12 |
| False positives | SB9 binaries, WDS pairs < 3", Gaia DR3 km/s RV variability, DR3 SB1/SB2, DR4 SB2 flag, resolved-double scans, TESS FPs, transit depth > 2.2 R_J | |

**Check of the method:** for 54 known planets, the Gaia DR4 astrometric mass matches the published mass (median ratio 1.04, 93% within 2×).

Tiers for the 4,665 potential planets (planet or probable planet; mass range reaching < 13 M_J; or a Gaia transit candidate):

| Tier | n |
|---|---|
| A already confirmed (known planet at the same period) | 131 |
| B independently supported (TESS transit 130; Hipparcos–Gaia / HARPS 14) | 143 |
| C Gaia DR3 + DR4 agree | 4 |
| X? mixed evidence | 13 |
| D Gaia DR4 only: no other data reaches these faint stars | 4,123 |
| X doubtful (km/s RV variation, binary catalogues, oversize transits, RV non-detection, stellar mass from PMa) | 251 |

**Habitable zone.** Bounds are Kopparapu+2014, using orbit-averaged flux (FLAME luminosity, DR4 Teff).
- 682 non-doubtful potential planets sit in the habitable zone: 533 in the conservative zone and 149 only in the optimistic zone. 170 of them stay inside it for their whole orbit.
- **Every one is a giant (about 1–15 M_J).** Gaia astrometry cannot see Earth-mass planets, so these are not Earth-like worlds. Large moons around them could be habitable.
- The habitable zone of F/G stars falls where Gaia's 1.5–5 yr periods are most sensitive, so the cluster there is partly a selection effect.
- **Confirmed giants in the habitable zone (tier A, 20):**
  - The whole orbit stays inside: 109 Psc b (HD 10697), HD 136118 b and TOI-1736 c.
  - Inside on average: GJ 876 b, HD 23079 b, HD 216437 b, HD 221287 b and 13 more.
- **Supported:** Gaia-ASOI-01095 and -03709, both about 12 M_J with Hipparcos–Gaia support; HD 95544 (about 7 M_J); and Gaia-ASOI-00011, an M-dwarf host where DR3 and DR4 found the same orbit.
- **Best new Gaia-only candidate:** Gaia-ASOI-06667.
  - Its host is a K dwarf 37 pc away.
  - The candidate has 1.4 M_J on a circular 402-day orbit, receives 0.93× Earth's flux, and has T_eq ≈ 273 K.
  - The period is close to one year, so it needs RV confirmation.
- Outputs:
  - `planets/potential_planets_catalog.csv` lists tier, evidence for, evidence against, context, habitable-zone status and flux for each candidate.
  - `planets/habitable_zone_candidates.csv` and `planets/habitable_zone_plot.png` cover the habitable zone.
  - `planets/cross_checked_all.csv` covers all 9,581 hosts.
  - `planets/cross_check_summary.json` has the counts.
  - Raw catalogues are in `cats/confirm/`.
- SIMBAD/CDS was down. VizieR was read from the Harvard mirror.

## 9. Conservative habitable zone (CHZ): other data, who else found them, and a strong catalogue (`hz_assess.py`, `hz_catalog.py`)

**Extra data checked for the 682 habitable-zone candidates:**

| Source | Covers | Result |
|---|---|---|
| NASA HEASARC X-ray catalogues (ROSAT 2RXS, XMM 4XMM, Chandra CSC, Swift 2SXPS) | 34 detected; the rest have ROSAT limits | Star activity and the X-ray dose the planet gets |
| NASA IRSA AllWISE | 139 with clean W3/W4 | 29 warm-dust excesses, measured against stars of the same Teff |
| NASA MAST GALEX | 49 FUV detections | UV environment |
| NASA Exoplanet Archive spectra tables (transmission/emission/direct) | all systems | **No atmospheric spectrum exists for any Gaia habitable-zone giant** |
| MAST JWST/HST/IUE/FUSE/EUVE archive at the strong hosts | 3 of the 10 checked so far (MAST was slow; `fetch_mast_strong.py` is still running) | none found |
| NASA HWO ExEP target list; Pandora target list | | no overlap |
| SIMBAD (Harvard mirror), PHL Habitable Worlds Catalog, exoplanet.eu (8,771 planets) | | who else has reported each planet |

These planets have no atmosphere data. None is known to transit (the transit chance is usually below 1%), and every one is too close to its star for the Roman Coronagraph to image. The habitable-zone "conditions" are therefore indirect:
- orbit inside the zone;
- a quiet main-sequence host older than 1 Gyr;
- planet mass large enough to form moons of 0.12 Earth masses or more (0.12 M_earth is about the minimum to hold an atmosphere).

Every candidate has an RV signal K above 20 m/s, so radial velocities are the confirmation route.

**Cross-catalogue `planets/chz_cross_catalog.csv`** (676 planet candidates that land in a habitable zone):

| Status | n |
|---|---|
| KNOWN (confirmed by others at the same period, e.g. 109 Psc b, HD 222582 b, HD 23079 b, GJ 876 b) | 11 |
| SUSPECTED BY OTHERS (Hipparcos–Gaia acceleration, Gaia DR3 list, TESS, SIMBAD; no confirmed planet) | 2 + 3 with mass not pinned |
| POTENTIALLY NEW, planet mass (28 of 32 hosts have no SIMBAD entry at all) | 32 |
| POTENTIALLY NEW, mass range still reaches above 13 M_J | 256 |
| NOT CHZ (122 borderline under a ±20% flux margin, 117 only in the optimistic zone, 24 hosts hotter than 7,200 K) | 263 |
| RULED OUT (81 brown-dwarf/stellar mass, 38 evolved host, 44 with evidence against: binary, RVs, PMa) | 163 |

**Strong habitable-zone giants `planets/strong_habitable_zone_giants.csv`** (10):
- **Selection:** the planet sits robustly in the CHZ, never leaves the optimistic zone, has a mass upper bound below 13 M_J, and orbits a main-sequence FGK host.
- **Confirmed:** 109 Psc b, 6.5 M_J, 33 pc. Its whole orbit is in the CHZ.
- **New, nine Gaia orbits of 4.7–9.4 M_J around 2.5–8.5 Gyr-old G/K stars at 62–300 pc:** Gaia-ASOI-03055, 00996, 00529, 04457, 06896, 06889, 00431, 04140 and 04955. None is in SIMBAD. Each could hold moons of 0.12 Earth masses or more.

**Strong small (possibly rocky) planets `planets/strong_habitable_small_planets.csv`:**
- **Selection:** 14 planets where our CHZ (Kopparapu, robust to 20%) and the PHL conservative sample agree. A further 6 agree but sit at the zone edge.
- **The 14:** Proxima Cen b, GJ 1061 d, Teegarden's Star c, GJ 1002 b, GJ 667 C e/f, Wolf 1069 b, TRAPPIST-1 e/f, TOI-715 b, Kepler-1649 c, Kepler-1229 b, Kepler-62 f and Kepler-442 b.
- **Atmosphere data:** only TRAPPIST-1 e and f among them have published JWST/HST transmission spectra (NASA Exoplanet Archive), and no atmosphere has been confirmed yet.
- **Disputed:** 51 planets where the catalogues disagree.

Plot: `planets/chz_strong_catalog_plot.png`.

## 10. Extra verification with data not used before (`fetch_verify.py`, `verify.py`)

Run on all 730 habitable-zone hosts; the counts below are for the 304 that are still candidates (KNOWN, SUSPECTED, POTENTIALLY NEW).

| Data | What it tests | Result |
|---|---|---|
| Keck/HIRES (Butler+2017), Lick (Fischer+2014), HARPS RVBank, **fitted with the Gaia orbit** (P, e, ω, T_peri fixed within errors, K free) | Is the Gaia-predicted RV wobble really there? | 21 fits, all for known planets. The predicted K is recovered: 109 Psc b 113±1 vs 115 m/s, HD 190228 92 vs 98, HD 214823 275 vs 280, HD 136118 197 vs 197, HD 202206 547 vs 571, HD 111998 87 vs 104. **This validates the Gaia masses and ephemerides. No new candidate has archival precise RVs.** |
| Gaia DR4 epoch RVs (`vari_rad_vel_statistics`), robust scatter, G ≤ 13 | An upper limit on the true mass (using the Gaia inclination) | 73 candidates have a limit. For 14 planet-mass new candidates it is 8–415 M_J, which **rules out a stellar companion** for 9 of them, including strong giants 03055 (< 37 M_J) and 06896 (< 53 M_J). It also excludes a star for 15 of the 259 "mass not pinned" cases, though none is pinned below 13 M_J. |
| Gaia DR4 scan-angle diagnostics (`spurious_signal`), calibrated on 66 confirmed astrometric planets | Could the orbit be a scanning artefact? | 5 mass-not-pinned candidates lie above the 99th percentile of the confirmed planets. 4.5% of confirmed planets and 8.8% of Gaia-only candidates exceed the 95th percentile, so this is a weak filter. |
| Gaia RVS double-line fraction, RVS trends, DR4 resolved pairs | Luminous or blended companions | 2 double-lined (06489, 06763), 1 RV-variable at 5 km/s (03733). 44 resolved bound pairs; none of them is a strong candidate. |
| LAMOST DR9 medium-res RVs | Second-instrument RV variability | 1 shows 48 km/s (03509) |
| Tokovinin Multiple Star Catalog, TESS eclipsing binaries, Gaia flares/rotation, Gaia RVS log g | Known multiples, eclipses, evolved hosts | Context only. The one TESS-EB hit (TOI-677, 11.24 d) is the known transiting planet. |
| ESO archive (HARPS, CORALIE, ESPRESSO, UVES…) and Keck archive (HIRES) | Unpublished spectra that could be reduced for RVs | 1,022 ESO spectra at 13 hosts and 280 HIRES frames at 5 hosts, almost all known planets. Only 1 new candidate has any ESO spectra (one UVES night, 05201), and 1 has 2 HIRES frames (04069). **The new candidates have essentially never been observed at high resolution.** |

**Verdicts (`planets/hz_verification.csv`):**

| Status | strengthened | weakened | no new test |
|---|---|---|---|
| KNOWN | 6 | 0 | 5 |
| SUSPECTED (all) | 4 | 0 | 1 |
| POTENTIALLY NEW, planet mass | 9 | 0 | 23 |
| POTENTIALLY NEW, mass not pinned | 12 | 8 | 236 |

- "Strengthened" for a new candidate means a stellar companion is excluded. It does not mean the planet is confirmed, since only precise RVs can do that.
- Gaia's own periodogram agreement is kept separately in `gaia_internal_check`, because it is not independent.
- **No planet-mass candidate, and none of the 10 strong giants, gained evidence against.** All 8 weakened cases are in the "mass not pinned" group, as expected for luminous companions.
- Plot: `planets/hz_verification_plot.png` (`verify_plot.py`).
- Per-star RV fits are in `planets/rv_ephemeris_fits.csv`, and the summary is in `planets/hz_verification_summary.json`.
- The DR4 `t_periastron` is counted from J2017.5. This was checked against the RV ephemerides of 109 Psc and HD 214823.

## Files
- `roman_carina_classified.parquet`: all 2.08 M composite sources, with predicted Ks, J−Ks, H−Ks, Teff, A0 and log g, six class probabilities, and a `reliable` flag.
- `roman_carina_L2_calibrated_classified.parquet`: 158,953 calibrated L2 sources on the two detectors, with 8-band AB magnitudes and errors, wing flags, Gaia DR4 astrometry, Teff/A0/log g, six class probabilities, `reliable` and `training_label`.
- `planets/`:
  - `gaia_dr4_planet_systems.csv`: ranked, with reasons.
  - `gaia_dr4_two_companion_systems.csv`: interpretation and quality columns.
  - `regions_3d.json` and `hosts_within_500pc_groups.csv`.
  - `in_roman_carina_field.csv`, `planet_candidates_overview.png` and `summary.json`.
- `regions/`: panels 01–16, plus L1 and L2 (composite vs calibrated).
- `regions.json`: per-region statistics.
- Pipeline scripts, in order:
  - Composite pipeline: `wcs_setup.py`, `downsample.py`, `detect.py`, `features.py`, `fetch_*.py`, `build_table.py`, `train_phot.py`, `train_class.py`, `halomask.py`, `maps.py`, `find_groups.py`, `galaxies.py`, `rank_gal2.py`, `regions.py`.
  - Calibrated-data and Gaia additions: `pick_roman.py`, `dl_roman.py`, `l2phot.py`, `calib_wing.py`, `fetch_dr4.py`, `fetch_dr4b.py`, `train_l2.py`, `validate_dr4.py`, `l2_panels.py`, `fetch_nea.py`, `planets.py`.
