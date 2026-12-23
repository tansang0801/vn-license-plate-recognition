# Đính chính notebook fine-tune — đúng ZIP209 v002

Người dùng chỉ định `D:/TLCN/hard-cases/combined-supplement-20261016-v002-all135/detection_supplement_209_20261016_v002.zip`. Bản bàn giao dùng riêng74ảnh trước đó là nhầm snapshot. Đã sửa cùng tên notebook ởproject và D:/TLCN/notebook; bản74 giữ trong artifacts v001 và supersededbackup của v002, không được dùng làm hướng dẫn hiện hành. Không có train nào được chạy từ bản nhầm.

## Cấu hình mới

- **29.942parenttrain+209=30.151train**, giữ **3.723validation**; **209=74cũ+135mới,639bbox**, không cộng209+74.
- ZIP209SHA `3e4973991e1913a0d720552913221bc32e2b7cd6d802ea4027113652e72e8ca2`; manifestSHA `9737677539adadf1f150456787acb8332f72668582ade815111a4cbdd8a02d70`. Giữ parentZIP và initialbest.pt augmentationB như trước. Run mới `merged-yolo11n-hardcases209-s20261007-20261016-v002`; source/namespace/schemafingerprint v2 chặn resume run74.
- Parse đúng `combined-plate-train-supplement/2`, giữ JPEG/PNG/WebPđuôi nguồn,209image-labelpairs, toànmetadata/audit trong ZIP theoallowlist/checksums. Parent/supplement/split/nhãn/modelapp không sửa. Notebook tựghép trên /content từ2ZIP; không dùng YAMLstandalone của supplement.
- Uniform1lượt/ảnh/epoch, không oversample ngầm.20epoch tốiđa603.020lượt ảnh/4.180lượt supplement/75.380updates ởbatch8/nbs8. Actualexposure/LR/updates/checkpoints/fullstate/resumegenerations như notebook trước.

## Kiểm đã chạy

ZIP209SHA/CRC/fullchecksums/roundtrip/decode209ảnh PASS. Pixel209so cache33.665parenttrain/val không cóexactmatch; cachehash ràngbuộc, không mởtestpayload. Đã tạo và kiểm derivative mới `D:\TLCN\derived\vnlp-hardcases-yolo\20261016-v002-verified`: **33.874cặp/34.439bbox fullSHA/decode/labels/geometry PASS**, valmembership cũ giữ nguyên.

Đã kiểm4oldtrain+toàn209supplement+4val input; normalizationfloat32/255mộtlần vàvalidation4mẫu tensor/nhãn khớpadapterparent. Loader2worker/epoch2,3/4batchPASS. NativeYOLO11n/head1class initializationstateexact; CPUloss/backward=15.625826finite, parametersunchanged.0optimizerupdates/0trainer.train/0GPU/0cài/tải/testpayload. nbformat/AST34cell/4helper/bảncopyhash/cờdefaultFalse PASS; **48testCPUfixtures PASS**, gồm chặn schema resumev1.

Kiểm banđầu phát hiện helperCRLF khác hash nguồnnhúngLF; đã chuẩnLF. Kiểm link đồngthời trênWindows bị chặnpathboundary khi ancestor đangđược tạo; đã precreate cây thưmụctĩnh, chạy lại trong derivative mới, giữ nguyên guard vàbảnpartial không dùng. CólibpngICCwarning nhưngdecode/hashđạt, không chỉnh ảnh. Sourcehelper đãkhóa hash trong suốt kiểmfull cuối; không dùng bằngchứng bản74 thay cho209.

## Giới hạn giữ nguyên và cần nhìn trước train

135nhãn mới là AIvisual-localization, **không phải135nhãnđượcngười dùng xácnhận từngbbox**. Giữ50draft/chưachắcđủ biển,5ảnh từngloại dooverlay/redaction/ngoàimiền và14cờeval/cùngnhóm pHash. Không tựloại/sửa, không gọi cờpHash làtrùngđãxácnhận; khôngkhẳngđịnhvalidation độc lập/sạchleakage. Notebookhiểnthị/lưusource-review-flags vàgắn hạnchế này vàoJSONmetrics.

0negativebackground. CảnhbáoCOOLRAY trong74cũvẫncònđúngvìgói209giữnguyênnhãn đó; cầnràtargetpolicy trướctrain. ParentQA vẫnpending/26partialplate; exposure mộtoldtestimageđãdùngapptrướckhibiếtmembership vẫnledger. Các kiểmstructuralPASS không xácnhận nhãn sạch hoặcmodeltốt hơn.

SetupCUDAA100/NMS/smoke/probe4updates/pilot/train/fullvaltrước-sau/resumequaruntimeColabmới **chưa chạy**. MặcđịnhFalse vàkhôngđọctest. Người dùngchủđộngchạythứtự README; khôngtựthaymodelapp.

[Notebook](D:/TLCN/notebook/train_yolo11n_hardcases_finetune.ipynb) · [README](D:/TLCN/notebook/README-hardcases-finetune.md) · [verificationJSON](D:/ChatGPT/TLCN-KLTN/artifacts/hardcase-finetune-20261016-v002/verification.json). NotebookSHA `67b9d1fce238dbb22e18b305fdaab0727bcbc24dab3744c7a74bbcb578e97403`. Hồsơ v002 cóintegration-audit,source-review-flags,delivery,testXML vàfullverification; nhật kýappend bảnđínhchính để không che lịch sửnhầm dataset.
