# Archive (8) OCR dataset contract

User requested a standalone OCR dataset from `C:\Users\PC\Downloads\archive (8)` and confirmed generated images may supplement training only. Output: `D:\Plate-Data-derived\archive8-ocr`, immutable version directories. Previous data6 processing is superseded as the active task; its artifacts are retained.

Prediction target: the complete character sequence of a supplied plate crop, including plates spanning multiple visual rows. Labels are transcripts, not character bounding boxes. No model training, augmentation, or model-specific resizing is included.

Use only `cropped`, `generated`, and their two Name/Label/Type CSVs. Preserve every original CSV row, source image SHA/stat, CSV SHA/line, raw label, and Type value. Type semantics remain undocumented. Normalize text to NFC; remove whitespace, `.` and `-`; preserve case and every alphabet character including Đ. Reject other punctuation and empty normalized strings. Do not infer characters from plate-format rules. Export source bytes under their actual JPEG/PNG extension.

Graph includes all source nodes, including exclusions. Union same encoded bytes, identical decoded RGB pixels/dimensions, equal normalized transcript, and cropped/generated filename candidates. Also conservatively union cropped near-image candidates where 64-bit dHash distance <=2, aspect ratio difference <=15%, and the 64x32 grayscale thumbnail mean absolute difference <=8/255. These edges are similarity evidence, not a vehicle identity claim; near search does not guarantee all scene/session lineage is known.

Any conflicting transcript within an exact-byte or exact-pixel bucket quarantines the entire connected group. The previously observed car_390 transcript/image discrepancy and the small type2_372 I/1 ambiguity are evidence-bound review flags, not automatic label corrections. Keep affected components outside every export. Other source labels remain `source_unreviewed`, not human-adjudicated ground truth.

Split deduplicated cropped images by complete group, with seed 20261003 and real-image target ratios 80/10/10, tolerance 2 percentage points. Seeded deterministic group ordering and greedy deficits; fail rather than break groups. Deduplicate decoded pixels within each source kind. Generated members of real validation/test groups are excluded, never moved to training. Generated-only groups can be training supplements, tagged as having no cropped filename anchor. No generated evaluation images.

Artifacts: source snapshot, source/sample accounting, graph edges/group map, exported manifest, image copies, UTF-8 headerless image-path TAB text label files, alphabet, split/config files, review queue, independent validation, and README. Validator independently rehashes/decodes exports, reconstructs text normalization and graph components, checks content/transcript/lineage group separation, generated training-only status, exact label-file accounting, and charset.

Structural validation can pass while transcript review remains incomplete. Evaluation on the cropped test partition measures this prepared source dataset, not deployment readiness; labels/provenance/license and unobserved scene overlap remain limitations. Training metrics would later include exact plate accuracy and character error rate; no performance claim is made here.
