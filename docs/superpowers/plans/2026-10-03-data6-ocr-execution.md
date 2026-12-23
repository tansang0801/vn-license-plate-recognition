# Data6 OCR execution checkpoints

Sequential execution; no training and no subagents. Original spec/plan remain authoritative.

## P1 code and fixture checkpoint

- Code: `scripts/data6_ocr_prepare.py`; tests: `tests/test_data6_ocr_prepare.py`.
- RED: missing module confirmed; GREEN: 10 tests, 9 passed, 1 Windows symlink privilege skip. Reparse rejection is also covered with a mock.
- Read-only audit inventory reconciliation: 4,564 records, 2,282 images, 2,282 labels, 57,649,775 bytes. Original image splits 1,598/456/228; dimensions 1,778 at 760×560 and 504 at 780×165.
- Full snapshot not run: O01/O02 NOT_RUN. D04 output root requires confirmation.
- Planned full snapshot cost: two hash passes = 115,299,550 bytes plus one verified label parse read. No image decoding or full audit rerun.
- Next: obtain D04, run P1 into a new version; implement remaining stages against isolated fixtures while waiting.

## P1 real snapshot checkpoint

- D04 approved by user in this chat: `D:\Plate-Data-derived\data6-ocr`.
- Artifact: `D:\Plate-Data-derived\data6-ocr\P1-20261003-v001`.
- Snapshot digest: `2dbd59984c0dbbb8377ae1492c9a95df9ae5a711c80ae8b85974e51cf772f085`.
- O01/O02 PASS: two hash passes and final listing verified; 9,128 hash file reads, 115,299,550 hash bytes plus 2,282 label parse reads / 742,746 bytes.
- 2,282 crops, 19,485 source annotations, **5 strict-invalid annotations** retained verbatim for review. Zero crop labels approved at P1.
- Next: P2 mapping package; D02/D03/D06 still pending.

## P1 v002 and P2 evidence checkpoint

- P1 v002 preserves parseable class/coordinates for strict-invalid rows; same snapshot digest, same 2,282 crops / 19,485 source annotations / 5 invalid annotations in 4 crops. Earlier P1/P2 v001 remains as history and is superseded.
- P2 v002: `D:\Plate-Data-derived\data6-ocr\P2-20261003-v002`; 688 crop overlays, all 32 observed class IDs, no audit count discrepancy. Class 18: 2 annotations in 2 crops; classes 19/24/26/32 absent and unsupported.
- O03 BLOCKED: schema is unsigned, characters remain null; D02/D03/D06 pending. Reviewer/source-document question sent after package creation; no reply yet at this checkpoint.
- Audit CSV reconciliation: 11,573 candidates involving data6, 0 exact data6 members, 0 retained near edges involving data6. No candidate auto-confirmed/unioned.
- P3–P7 code implemented and exercised only with synthetic temporary fixtures; production stages not started because O03 is blocked. No human approvals or dataset readiness inferred from fixtures.

## Verification and provenance hardening checkpoint

- Data6 fixtures cover strict parsing, invalid raw evidence, same-stat image/label drift in pass two, missing/orphan paths, Unicode/casefold collision, reparse, BOM/booleans, signed mapping, corrections/add/delete, two rows, second review, pending crop exclusion, exact transcript conflicts, external bridges, candidate/rejected edges, deterministic grouping/split, Decimal rounding and independent semantic fault injection.
- Independent semantic injections update dependent hashes so bbox/order faults reach ROUND_TRIP_ERROR / TRANSCRIPT_MISMATCH. Export hardlinks are rejected.
- Full pytest initially hit pre-existing permission denial in `Temp\pytest-of-PC`; a fresh exclusive project fixture directory resolved it. The first report driver had an import-path error; that failed report remains at implementation v001, and the fixed driver/report uses v002.
- Final stage provenance captures loaded module hashes before processing, records dependency code and disk preflight, and keeps checks/provenance/run/failure artifacts on failure.
- A final real P1/P2 v003 will supersede earlier development packages, with these provenance checks and immutable outputs. Only source hashing/label parsing/evidence rendering is authorized; mapping/acceptance/graph/split approvals remain separate.

## Final P1/P2 v003 checkpoint and handoff

- Current artifacts: `D:\Plate-Data-derived\data6-ocr\P1-20261003-v003` and `P2-20261003-v003`. Earlier packages remain intact and superseded.
- P1 snapshot digest unchanged: `2dbd59984c0dbbb8377ae1492c9a95df9ae5a711c80ae8b85974e51cf772f085`; provenance hash `a8b07ad246e99366a3571b5dd7742eb3c1a8bb689006a59d5d03d718ffaf0728`.
- P2 provenance hash `31de7a6799431a88e7f06a46d1c544911f81c56afc2774d251360b32929a8a67`; 688 overlays, 32 observed IDs, zero audit count discrepancies, schema unsigned.
- O01/O02 PASS; O03 BLOCKED; O04–O13 NOT_RUN on real data; O14/O15 BLOCKED. 2,282 pending crop reviews; accepted/approved=0; quarantine/rejected adjudication counts not yet established. No real groups/export/splits/test seal.
- Current P1 reads: 2 passes, 9,128 hash reads / 115,299,550 bytes plus 2,282 label reads / 742,746 bytes. Current P2: 688 image reads / 17,689,149 bytes.
- All three real versions: 6 source hash passes; 36,294 source image/label reads / 401,194,335 bytes including parse/evidence. No full audit rerun.
- Final verification: 151 pytest tests and 51 subtests passed, 2 symlink skips; 33 data6 unittest methods. Code hashes match verification and final stage provenance. Coverage per production module exceeds 80% lines; no claim of full branch coverage.
- Full handoff: `artifacts/data6-ocr-implementation-20261003-v002/REPORT.md`, machine `handoff.json`, `verification.json`, `code-review.md`, `REVIEWER_GUIDE.md`, and invalid-source annotation ledger.
- Next: named reviewer/source evidence and signed mapping (D02/D03/D06); generate full P3 package only after O03. Split policy deferred until real group/class/layout statistics; no training/readiness approval inferred.

## Sampled mapping check requested by user

- Supplemental evidence: `D:\Plate-Data-derived\data6-ocr\mapping-check-20261003-v001`; no original P1/P2 package modified.
- Visually inspected 64 annotation/overlay samples: first 2 P2 evidence rows for each of 32 observed class IDs, including both examples of rare class 18. This is a deterministic sample, not full source adjudication.
- Samples of 31 classes support the 0–9 then A–Z convention: 60 readable matching samples, 2 consistent but blurred (second N/23 and P/25), 2 unresolved 1/I examples of class 18.
- Class 18 boxes in `images/train/6CarLongPlate286.jpg` and `images/train/6CarLongPlate11.jpg` look like digit 1 in 51A… and 51F…. Suspected source misclassifications; class 18 semantics unresolved, no correction applied, independent human review needed.
- Class 19/24/26/32 remain absent/unsupported; J/O/Q/W are convention predictions only.
- Proposed schema fills 31 observed classes, retains null for class 18 and absent classes, and remains unsigned/pending. O03 BLOCKED; P3 not run; accepted/approved counts unchanged.
- REPORT.md SHA-256: `6a1f7d5c71b9db4b7481be6e022ba167c4780e5d67d41e8c8b2de55425ad5efb`; provenance SHA-256: `bb963fc868f848157817dcf590ea4d86dad6873e25ecb2c22b131ff5c6f7cb2d`.
- No source image/label reads for this supplemental check: existing P1 metadata and P2 overlays reused and SHA verified. Next: resolve 18 versus 1 semantics from source documentation or independent review, then complete mapping signoff/text policy.

## User-supplied archive (8) inspection

- User requested checking `C:\Users\PC\Downloads\archive (8)`. Read-only inspection artifact: `artifacts/archive8-inspection-20261003-v001/REPORT.md`, `inspection.json`, `image-inventory.csv`, `LABEL_ISSUES.md`, and checksums.
- 6,643 cropped JPEG files / matching CSV rows; 5,547 generated files / matching CSV rows, all PNG bytes despite .jpg suffix. Header opens passed; not full pixel-decode or label-quality validation. Eight selected images viewed directly.
- CSV schema Name/Label/Type contains transcripts, no per-character boxes or class-ID declaration. Type semantics undocumented here. Character Đ is present; archive cannot be assumed to use the data6 36-class contract.
- 12,190 image hashes compared against existing P1 data6 image SHA values: zero same-byte matches. No CSV transcript matching 51A45974 or 51F22261. Resized/cropped/re-encoded overlap remains untested.
- Cropped has 93 same-byte groups, generated 160. Two cropped same-byte groups have conflicting transcripts: car_338/car_352 (30A 31588 vs 30A 34588) and car_522/car_553 (30G 31553 vs 80G 31553). Viewed images support 30A 34588 and 30G 31553. car_390 CSV BOE90955 also conflicts with visible 30E-909.55. No corrections applied or approvals inferred.
- 5,445 generated/cropped filename pairs have corresponding transcripts; 102 generated names lack their expected crop filename. This is candidate lineage evidence, not a proven derivation or safe split.
- Complete inventory pass read 36,483,670 archive bytes (images plus two CSVs), in addition to preceding exploratory/sample reads. No data6 image/label rereads, no pipeline admission, no training or augmentation. O03 remains BLOCKED.
- REPORT SHA-256 `39082440863c3da42e8668d74e1884d1eae539d6f182444bf6cc8a404ef5ee2b`; inspection SHA-256 `dd0998f6e6db59f9c0592950251e3656041d08d68aec1d89171b89d107f63eac`.
