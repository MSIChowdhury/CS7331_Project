# Split-block/GEMM INT8 setup

All 26 weighted SECOND operators have an INT8 implementation. Use src.pipeline.second_matched_backend.SecondMatchedGemmBackend for the compared FP16/INT8 pair. The parent SecondGemmBackend's provisional FP16 branch lowers sparse normalization to FP16; it is bootstrap evidence only and must not be used for the accepted comparison. The corrected subclass restores original FP32 normalization and FP32 sparse operation boundaries; the INT8 execution is unchanged.

All engines, original fixed checkpoint and calibration tensors stay local/ignored. setup.json hashes both block engines per tier and all frozen training producer inputs. The setup's elapsed_seconds/finished_utc fields cover the build/deconvolution-check section; final production pipeline checks occurred afterward. They are not a pipeline latency or complete job-time measurement. Full accepted evidence and final accuracy are linked from ../2026-10-05-second-backend-review.
