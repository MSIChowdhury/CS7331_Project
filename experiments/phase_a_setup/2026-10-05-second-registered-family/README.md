# Registered matched SECOND execution family

The actual job runner now loads the frozen SecondMatchedGemmBackend for SECOND/KITTI FP16 and INT8. Registration verifies the pinned checkpoint/config/OpenPCDet/manifest identities, exact 100 training calibration identities, cached calibration tensor hashes, all 26 native weighted instruction mappings, engine/inspector/source hashes, existing matched full-validation accuracy and production-stage evidence. The prior provisional FP16 baseline is not loaded.

[Family identity](family.json) and [updated inventory](inventory.json) are the execution registry. The historical eleven-path inventory and old SECOND baseline remain preserved. There are now twelve registered execution paths, twelve unavailable paths, and zero reviewed full-study measurement contracts.

The dispatcher is src/pipeline/study_backends.py, called by scripts/run_phase_b.py. Existing forwards and the legacy StageHarness.from_spec implementation are preserved. Every registered SECOND load verifies the family and dependencies; a stale, mismatched or unsupported registration is rejected.

The matched pair retains all 26 weighted operators, FP32 sparse/deblock checkpoint normalization, folded TRT block BatchNorm and all deployment conversion/padding/layout/scaling/stream costs. Existing full KITTI validation remains unchanged: Car moderate strict 3D R11 78.6112% FP16 versus 68.3327% INT8, with the substantial class/difficulty losses retained. Registration is execution acceptance, not permission to claim a speedup or accuracy preservation.

The six registered PointPillars BF16/FP8/INT8 paths still contain weighted FP16 transposed-convolution fallbacks (three per KITTI path, two per nuScenes path). They remain disclosed mixed precision and need further backend work under the full-native target, in addition to the twelve unavailable cells.

[Full regression evidence](full-tests.txt): 147 tests passed, eight upstream warnings. New tests reject missing/duplicate/stale/wrong-format/unexecuted accumulator maps, false uniformity, unsupported tiers, changed factories/checkpoints/manifests/calibration roles, and invalid native coverage/fallback metadata. Version-1 frozen readiness records are historical; the current v2 contract and current smoke/operator audit supersede them.

Reproduce in bmq:sparse-int8 with the repository mounted at /workspace:

    python -m scripts.register_second_family --output NEW_REGISTRATION_DIR
    python -m scripts.audit_precision_contract --inventory NEW_REGISTRATION_DIR/inventory.json --output NEW_CONTRACT_DIR
    python -m scripts.run_phase_b --inventory NEW_REGISTRATION_DIR/inventory.json --smoke --frames 2 --output NEW_SMOKE_DIR

The full Phase B command remains gated until all 24 measurement contracts and A5 are reviewed. No detector training, new scope, latency/energy study, E1-E4 result or Phase C work was performed.
