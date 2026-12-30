# Task 4.3 — Data Source Research and Collection Plan (Revision V2)

**Stage:** 4 (Dataset Collection & Preparation)
**Task:** 4.3 — Data Source Research and Collection Plan
**Status:** Revised draft for approval (no images downloaded yet)
**Revision:** V2 — applies user-mandated corrections

---

## Objective

Identify, evaluate, and document potential image sources for the five approved Cambodian freshwater fish species so that a legally compliant, license-aware collection plan can be approved before any download begins.

Approved species (from `dataset/metadata/class_map.json`):
1. `anabas_testudineus` — *Anabas testudineus*
2. `barbonymus_gonionotus` — *Barbonymus gonionotus*
3. `channa_micropeltes` — *Channa micropeltes*
4. `channa_striata` — *Channa striata*
5. `pangasianodon_hypophthalmus` — *Pangasianodon hypophthalmus*

---

## 1. Candidate Image Sources

### 1.1 iNaturalist (https://www.inaturalist.org)

- **URL:** https://www.inaturalist.org
- **API:** https://api.inaturalist.org/v1/observations
- **Species coverage:** Observations exist for all five species. Observations are geotagged, so Cambodian records can be filtered by place (Cambodia / Southeast Asia).
- **Licensing — CRITICAL DISTINCTION:**
  - iNaturalist has **two separate license fields**: the **observation license** (covers the observation record/metadata) and the **photo license** (covers the individual image).
  - The **photo-level license** is the primary license check for image eligibility. The observation license does NOT determine image reuse rights.
  - Both licenses must be recorded, but only the photo license governs download and use decisions.
- **Per-photo data to collect (for every candidate):**
  - `observation_id`
  - `photo_id`
  - `photo_url`
  - `observation_url`
  - `observation_license`
  - `photo_license`
  - `creator` (observer/uploader name)
  - `attribution`
  - `taxon identification status` (community ID vs. observer ID; research-grade vs. needs ID)
  - `observed country`
  - `quality_grade` (research / needs_id / casual)
- **Unknown or missing photo licenses:** Must be excluded. A photo with no stated license does not default to open reuse.
- **Attribution:** CC BY / CC BY-SA require creator credit + license link + change indication. CC0 requires none (courtesy only). NC variants prohibit commercial use. ND variants prohibit redistribution of modified images.
- **API usage policy:**
  - The iNaturalist API is read-only JSON REST. Do not scrape the website.
  - Rate limits apply — must be modest, cache results, and identify the application via User-Agent.
  - Bulk pulls should use the official open-data dumps (https://www.inaturalist.org/pages/export) rather than hammering the API.
  - Respect `X-RateLimit-*` response headers.
  - Add delays between requests; do not exceed documented rate limits.
- **Relevance to Cambodian context:** Geotagged Cambodian observations provide species-in-habitat images, but count per species in Cambodia may vary. Actual counts must be measured via API queries (see Section 6).

### 1.2 FishBase (https://www.fishbase.se)

- **URL:** https://www.fishbase.se
- **Species coverage:** All five species have FishBase species pages with photos and Cambodia occurrence records. FishBase aggregates images from contributors.
- **Licensing — CRITICAL DISTINCTION:**
  - FishBase general content licensing does NOT automatically grant rights to every photograph.
  - Each photo on a species page has its own individual copyright/license statement.
  - For every candidate image, inspect the individual copyright/license statement on the photo's own page.
- **Per-image data to collect (for every candidate):**
  - Original photographer or institution
  - Original image page URL
  - Individual license/copyright statement
  - Reuse permission status (clear permission / permission required / excluded)
- **Attribution:** Contributor credit required per photo; check each image's stated license.
- **Download restrictions:** No bulk download API for images; manual per-image download from species pages. Respect FishBase terms of use.
- **Exclusion rule:** Exclude images without clear reuse permission. Request permission where required.
- **Relevance:** High for taxonomic verification; image availability varies. Do not assume images visible on a species page are freely reusable.

### 1.3 GBIF (https://www.gbif.org)

- **URL:** https://www.gbif.org
- **API:** https://api.gbif.org/v1/
- **Species coverage:** Occurrence records exist for the five species; some include media. Cambodian records can be filtered by country.
- **Licensing — CRITICAL DISTINCTION:**
  - GBIF has **two separate license fields**: the **occurrence record license** (covers the occurrence data) and the **multimedia/photo license** (covers the image).
  - The **media license** is the primary license check for image eligibility. The occurrence license does NOT determine image reuse rights.
  - Do not use the occurrence license as a substitute for the media license.
- **Per-media data to collect (for every candidate):**
  - `occurrenceID`
  - `media identifier`
  - `media creator`
  - `media rights holder`
  - `media license`
  - `media format`
  - `source record URL`
  - `country`
  - `scientific name`
- **Attribution:** Per-license obligations (same as Creative Commons CC variants).
- **Download restrictions:** API rate limits; bulk downloads available via GBIF download request system (queued, not instant). Prefer GBIF downloads over API hammering for large pulls.
- **Relevance:** Moderate — occurrence records with media for Cambodia; good for wild-habitat images but variable coverage. Actual counts must be measured (see Section 6).

### 1.4 WorldFish / IFReDI (Cambodia)

- **URL:** https://www.worldfishcenter.org; Inland Fisheries Research and Development Institute (IFReDI), Cambodia
- **Species coverage:** WorldFish and IFReDI work on Cambodian freshwater fisheries (Mekong, Tonlé Sap), including *Channa* spp. and *Pangasianodon hypophthalmus*. No consolidated public image dataset for these five species was found.
- **Licensing:** Institutional; requires direct contact and permission.
- **Attribution:** Institutional credit required.
- **Download restrictions:** No public download; requires formal request to IFReDI or WorldFish Cambodia.
- **Relevance:** High potential for Cambodia-specific images but not immediately accessible. Should be pursued as a supplementary source, not primary.

---

## 2. Creative Commons License Policy

### 2.1 Full License Table

| License | Commercial use | Modification allowed | Attribution required | Can share derivative? | Training use policy |
|---|---|---|---|---|---|
| CC0 | ✅ Yes | ✅ Yes | ❌ No (courtesy only) | ✅ Yes | ✅ Approved baseline |
| CC BY | ✅ Yes | ✅ Yes | ✅ Yes | ✅ Yes (with attribution) | ✅ Approved baseline |
| CC BY-SA | ✅ Yes | ✅ Yes (same license) | ✅ Yes | ✅ Yes (share-alike) | ⚠️ Manual review |
| CC BY-NC | ❌ No | ✅ Yes | ✅ Yes | ✅ Yes (non-commercial) | ❌ Excluded from initial training |
| CC BY-NC-SA | ❌ No | ✅ Yes (same license) | ✅ Yes | ✅ Yes (non-commercial, share-alike) | ❌ Excluded from initial training |
| CC BY-ND | ✅ Yes | ❌ No | ✅ Yes | ❌ No derivatives | ❌ Excluded from initial training |
| CC BY-NC-ND | ❌ No | ❌ No | ✅ Yes | ❌ No derivatives | ❌ Excluded from initial training |
| All Rights Reserved | ❌ No | ❌ No | N/A | ❌ No | ❌ Excluded |
| Unknown license | ❌ Unknown | ❌ Unknown | ❌ Unknown | ❌ Unknown | ❌ Excluded |

### 2.2 Conservative Initial Policy (Project Policy — Not a Universal Legal Conclusion)

- **APPROVED BASELINE:** CC0, CC BY
- **MANUAL REVIEW:** CC BY-SA
- **EXCLUDED FROM INITIAL TRAINING DATASET:** CC BY-NC, CC BY-NC-SA, CC BY-ND, CC BY-NC-ND, All Rights Reserved, Unknown

This policy is a conservative project-level decision, not a universal legal conclusion. It reflects a preference for maximum reuse flexibility (training, augmentation, dataset sharing, model distribution, future commercial deployment). Different projects with different risk tolerances may adopt different policies.

### 2.3 Implications for Training, Augmentation, Dataset Sharing, Model Distribution, and Commercial Deployment

| Activity | CC0 / CC BY | CC BY-SA | NC / ND / ARR / Unknown |
|---|---|---|---|
| Model training | ✅ Allowed | ⚠️ Manual review (share-alike implications for model) | ❌ Excluded from initial baseline |
| Data augmentation (crop, flip, color jitter) | ✅ Allowed | ⚠️ May trigger share-alike on derivatives | ❌ Excluded |
| Dataset sharing / redistribution | ✅ Allowed (with attribution for CC BY) | ⚠️ Must share under same license | ❌ Excluded |
| Model distribution (weights, checkpoints) | ✅ Allowed | ⚠️ Unclear whether model weights are "derivative works" — requires legal review | ❌ Excluded |
| Commercial deployment | ✅ Allowed | ⚠️ Potentially restricted if model is considered derivative | ❌ Excluded |
| Academic publication of results | ✅ Allowed | ✅ Allowed (with license compliance) | ❌ Excluded from initial baseline |

### 2.4 Official Creative Commons Reference

- Creative Commons guidance on using CC-licensed works for AI training: https://creativecommons.org/using-cc-licensed-works-for-ai-training-2/

---

## 3. Species Availability Evidence Status

**No API queries have been performed yet.** All values below are marked `Not yet measured`. No counts may be invented.

| Metric | *Anabas testudineus* | *Barbonymus gonionotus* | *Channa micropeltes* | *Channa striata* | *Pangasianodon hypophthalmus* |
|---|---|---|---|---|---|
| Global iNaturalist observation count | Not yet measured | Not yet measured | Not yet measured | Not yet measured | Not yet measured |
| Cambodian iNaturalist observation count | Not yet measured | Not yet measured | Not yet measured | Not yet measured | Not yet measured |
| Research-grade count | Not yet measured | Not yet measured | Not yet measured | Not yet measured | Not yet measured |
| Count with licensed photos | Not yet measured | Not yet measured | Not yet measured | Not yet measured | Not yet measured |
| Count with CC0 photos | Not yet measured | Not yet measured | Not yet measured | Not yet measured | Not yet measured |
| Count with CC BY photos | Not yet measured | Not yet measured | Not yet measured | Not yet measured | Not yet measured |
| Global GBIF occurrence count | Not yet measured | Not yet measured | Not yet measured | Not yet measured | Not yet measured |
| Cambodian GBIF occurrence count | Not yet measured | Not yet measured | Not yet measured | Not yet measured | Not yet measured |
| GBIF records with media | Not yet measured | Not yet measured | Not yet measured | Not yet measured | Not yet measured |
| FishBase candidate photo count | Not yet measured | Not yet measured | Not yet measured | Not yet measured | Not yet measured |
| Candidates requiring manual review | Not yet measured | Not yet measured | Not yet measured | Not yet measured | Not yet measured |

These metrics will be populated during Task 4.4 (data collection) using reproducible API queries. No qualitative labels (Good, Moderate, Low) are used as confirmed results.

---

## 4. Proposed Image Metadata Schema

Every downloaded image must have a corresponding metadata record. Unknown values must be `null` or explicitly marked `"unknown"`.

| Field | Type | Description |
|---|---|---|
| `image_id` | string (UUID) | Unique identifier for the image record |
| `class_id` | integer | Class ID from `class_map.json` (0–4) |
| `class_name` | string | Folder identifier (e.g., `anabas_testudineus`) |
| `scientific_name` | string | Binomial name from `class_map.json` |
| `source_name` | string | Source platform: `iNaturalist`, `GBIF`, `FishBase`, `IFReDI`, etc. |
| `source_record_id` | string | Source-specific record/observation ID |
| `photo_id` | string | Source-specific photo/media ID |
| `source_page_url` | string | URL of the source page where the image was found |
| `original_image_url` | string | Direct URL of the original image file |
| `license_code` | string | License code (e.g., `CC0`, `CC-BY-4.0`, `CC-BY-SA-4.0`) |
| `license_url` | string (URL) | URL to the license text |
| `creator` | string | Photographer/observer name |
| `rights_holder` | string | Rights holder if different from creator |
| `attribution_text` | string | Full attribution string for the image |
| `observation_date` | string (ISO 8601) | Date the image was taken/observed |
| `collection_date` | string (ISO 8601) | Date the image was downloaded |
| `country` | string | Country where image was taken |
| `location` | string | Location description (if available) |
| `wild_or_farmed` | string | `"wild"`, `"farmed"`, or `"unknown"` |
| `identification_status` | string | `"research_grade"`, `"needs_id"`, `"community_id"`, etc. |
| `verification_status` | string | `"accepted"`, `"rejected"`, `"manual_review"`, `"pending"` |
| `verification_notes` | string | Notes from scientific/quality review |
| `file_name` | string | UUID-based filename (e.g., `<uuid>.jpg`) |
| `relative_path` | string | Path relative to project root (e.g., `dataset/raw/anabas_testudineus/<uuid>.jpg`) |
| `sha256` | string | SHA-256 hash of the image file |
| `image_width` | integer | Image width in pixels |
| `image_height` | integer | Image height in pixels |
| `mime_type` | string | MIME type (e.g., `image/jpeg`) |
| `download_timestamp` | string (ISO 8601) | Timestamp of download |

**Provenance preservation rule:** Original source metadata must be preserved after UUID renaming. The metadata record links the renamed file back to its source.

---

## 5. Image Quality and Scientific Verification Procedures

### 5.1 Species Identification Verification
- Do not accept automatic source labels (iNaturalist taxon ID, GBIF scientific name) as sufficient for acceptance.
- Each image must be reviewed for correct species identification by a human reviewer.
- Images where species identity is uncertain must be flagged `"manual_review"` and excluded from the training set until resolved.
- Record verification status and notes in metadata.

### 5.2 Image Focus and Resolution
- Reject images that are severely out of focus or below a minimum resolution threshold (to be defined during collection, e.g., minimum 224×224 pixels for model input).
- Slightly soft images may be accepted if the fish is identifiable.

### 5.3 Fish Visibility
- The target fish must be clearly visible and identifiable in the image.
- Images where the fish is too small, too dark, or obscured must be rejected or flagged.

### 5.4 Occlusion
- Images with significant occlusion (fish partially hidden by objects, vegetation, or other fish) should be flagged for review.
- Minor occlusion acceptable if species is still identifiable.

### 5.5 Multiple Fish in One Image
- Images containing multiple fish of the same species: acceptable if the target species is clearly identifiable.
- Images containing multiple different species: flag for review; may be excluded to avoid label ambiguity.
- Record whether multiple fish are present in metadata (verification_notes).

### 5.6 Background Quality
- Background should not dominate or obscure the fish.
- Underwater and above-water images both acceptable if fish is identifiable.
- Aquaculture/farmed backgrounds should be documented (`wild_or_farmed` field).

### 5.7 Farmed vs Wild Classification
- Classify each image as `"wild"`, `"farmed"`, or `"unknown"`.
- For *Pangasianodon hypophthalmus*, farmed images may dominate; document the ratio.
- Aim for a balanced mix where possible; document any imbalance.

### 5.8 Uncertain Labels
- Images with uncertain species identification: mark `verification_status = "manual_review"`.
- Do not include uncertain images in the training set without resolution.
- Maintain a separate review queue.

### 5.9 Duplicate and Near-Duplicate Handling
- **Exact duplicates:** SHA-256 hash comparison. Remove exact duplicates.
- **Near-duplicates:** Perceptual hashing (pHash) + SSIM comparison. Flag and review near-duplicates.
- **Leakage prevention:** Group related images by observation, capture session, or source before splitting.
- Duplicate report → `dataset/metadata/duplicate_report.json` (created during Task 4.4+).

---

## 6. Dataset Splitting and Leakage Prevention

### 6.1 Target Counts
- **200 images per species** → **1,000 total target**
- Split ratios: 70% training / 15% validation / 15% testing
- Per species: ~140 train / ~30 val / ~30 test (exact counts determined by group-aware splitting)

### 6.2 Split Timing
- Splitting must occur **after** quality control and duplicate grouping.
- Do not create the split manifest during Task 4.3.
- The split manifest (`dataset/splits/split_manifest.json`) will be created during Task 4.4+.

### 6.3 Leakage Prevention
- Where reliable metadata exists, group related images by observation, capture session, or source to prevent leakage across splits.
- All three models (MobileNetV2, YOLOv8 Classification, YOLO26 Classification) must use the **same frozen split manifest**.
- The test set must remain frozen until final evaluation.

### 6.4 Frozen Test Set
- Once the test set is frozen, it must not be modified.
- The frozen manifest's SHA-256 hash must be recorded in `TrainingRuns` and `ModelMetrics` (Excel database).

---

## 7. Collection Rules (Enforced During Download)

1. Record the license code and URL for every downloaded image.
2. Record the original photo URL and observer/creator name.
3. Record the observation/record ID and source platform.
4. Store provenance metadata alongside each image (not inside the image binary).
5. Exclude all-rights-reserved and ND-licensed images from the training set (or flag for review).
6. NC-licensed images flagged for non-commercial-use-only scope.
7. Use UUID filenames for stored images (no original filenames).
8. Preserve original source metadata after UUID renaming.
9. Use relative paths only (no absolute paths, no binary image data in Excel).

---

## 8. Proposed Collection Workflow (Not Yet Executed)

1. **Query iNaturalist API** for each species, filtered by place (Cambodia) and quality_grade=research. Collect observation IDs, photo IDs, photo URLs, licenses, and attribution per the field list in Section 1.1.
2. **Query GBIF** for each species occurrence records with media in Cambodia. Collect record IDs, media IDs, media URLs, media licenses per the field list in Section 1.3.
3. **Manually review FishBase** species pages for additional photos and individual licenses per Section 1.2.
4. **Contact IFReDI/WorldFish** (optional, supplementary) for institutional image access.
5. **Download only approved-license images** (CC0, CC BY baseline) into `dataset/raw/<class_name>/` using UUID filenames.
6. **Generate duplicate report** (SHA-256 exact + perceptual hash near-duplicate) → `dataset/metadata/duplicate_report.json`.
7. **Build split manifest** (70/15/15, group-aware) → `dataset/splits/split_manifest.json`.
8. **Run leakage audit** before freezing test set.

---

## 9. Risks and Mitigations

| Risk | Mitigation |
|---|---|
| Low image count for some species in Cambodia | Expand to Mekong/SE Asia region; document geographic scope |
| Mixed licensing complicates training | Filter to CC0/CC BY baseline; flag NC/ND/SA separately |
| Farmed vs wild images for *Pangasianodon hypophthalmus* | Document source context; balance in split |
| Near-duplicate images across sources | SHA-256 + perceptual hash + SSIM audit before splitting |
| Data leakage across splits | Group-aware splitting by observation/session/source |
| Khmer names unverified | Remains `null` / `"unverified"` — not affected by image collection |
| Incorrect species identification in source data | Human verification step; reject uncertain images |
| Missing or unknown licenses | Exclude from collection; do not assume open reuse |

---

## 10. No Downloads Performed

This plan is research and documentation only. No images have been downloaded. No files under `dataset/` have been created or modified by this task. `class_map.json` has not been modified.

---

**Awaiting approval to proceed with image collection per this plan.**

---

## Change Summary (Before/After)

### Section 1 (Candidate Sources)
- **Before:** Single license field mentioned for iNaturalist; no distinction between observation and photo licenses.
- **After:** Explicit distinction between observation license and photo license for iNaturalist; photo-level license is primary check. Per-photo field list added. Unknown/missing licenses excluded.
- **Before:** GBIF mentioned per-record media license only.
- **After:** Explicit distinction between occurrence license and media license; media license is primary check. Per-media field list added.
- **Before:** FishBase licensing described as "image licenses vary per contributor photo."
- **After:** Explicit statement that FishBase general content licensing does not grant rights to every photo; per-image copyright inspection required; exclude images without clear reuse permission.
- **Before:** No API usage policy details.
- **After:** iNaturalist API rate limits, caching, User-Agent identification, and open-data dump recommendation documented.

### Section 2 (Licensing)
- **Before:** 6-license table (CC0, CC BY, CC BY-SA, CC BY-NC, CC BY-NC-ND, All Rights Reserved). CC BY-SA grouped as "allowed."
- **After:** 9-license table (added CC BY-NC-SA, CC BY-ND, Unknown). Conservative policy: CC0+CC BY approved baseline, CC BY-SA manual review, all others excluded. Implications table added. Official CC reference link added.

### Section 3 (Species Availability)
- **Before:** Qualitative labels (Good, Moderate, Low) used as confirmed results.
- **After:** All metrics marked "Not yet measured." No fabricated counts. Reproducible measurement table defined.

### Section 4 (Metadata Schema)
- **Before:** Not present.
- **After:** Complete 26-field metadata schema with types, descriptions, and provenance preservation rule.

### Section 5 (Quality and Verification)
- **Before:** Not present.
- **After:** Explicit procedures for species ID verification, focus/resolution, visibility, occlusion, multiple fish, background quality, farmed vs wild, uncertain labels, duplicate handling.

### Section 6 (Splitting and Leakage)
- **Before:** Brief mention of 70/15/15 split and group-aware splitting.
- **After:** Target counts (200/species, 1000 total), split timing (after QC), leakage prevention details, frozen test set requirement, SHA-256 hash recording.

### Section 7 (Collection Rules)
- **Before:** 6 rules.
- **After:** 9 rules (added UUID filenames, provenance preservation, relative paths only).

### Section 8 (Workflow)
- **Before:** 8 steps.
- **After:** 8 steps with explicit field references to Sections 1.1 and 1.3.

### Section 9 (Risks)
- **Before:** 6 risks.
- **After:** 8 risks (added incorrect species ID and missing/unknown licenses).

---

## Sources and Official Documentation Consulted

1. iNaturalist API documentation: https://api.inaturalist.org/v1/
2. iNaturalist open data export: https://www.inaturalist.org/pages/export
3. FishBase species pages: https://www.fishbase.se
4. GBIF API documentation: https://api.gbif.org/v1/
5. GBIF download system: https://www.gbif.org/occurrence/search
6. WorldFish: https://www.worldfishcenter.org
7. IFReDI (Cambodia): Inland Fisheries Research and Development Institute
8. Creative Commons — Using CC-Licensed Works for AI Training: https://creativecommons.org/using-cc-licensed-works-for-ai-training-2/
9. Project `class_map.json`: `dataset/metadata/class_map.json` (5 approved species, class IDs 0–4)

---

## Final Status

**READY FOR APPROVAL** (pending user review of revisions)

No images downloaded. No dataset files modified. No packages installed. `class_map.json` unmodified. Task 4.4 not started.

---

*This document is a research and planning artifact only. It does not constitute legal advice. License compliance must be verified per-image during collection.*
