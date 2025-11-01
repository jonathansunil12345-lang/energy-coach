# Quantization & Edge Deployment Playbook

## Objectives
- Compress PyTorch models (tree baseline, N-BEATS, future TFT/TS2Vec) for Raspberry Pi / ESP32 class targets.
- Maintain <150 ms end-to-end latency with <75 MB memory footprint on Raspberry Pi 4.
- Provide fallback rule-based logic if ML inference fails on-device.

## Workflow
1. **Freeze Training Artifacts**
   - Export baseline and N-BEATS checkpoints (`models/`) to ONNX via `torch.onnx`.
   - Log calibration datasets (7 days of representative load traces) under `data/interim/calibration/`.
2. **Dynamic Range Quantization**
   - Use `onnxruntime.quantization.quantize_dynamic` to produce INT8 weights for rapid evaluation.
   - Measure accuracy drift vs. floating-point using `scripts/evaluate_quantized.py` (to be implemented).
3. **Full Integer Quantization for TFLite**
   - Convert ONNX → TFLite with `tf.experimental.tensorrt.Converter` or direct PyTorch → TFLite via `torch.export` + `tflite_convert`.
   - Apply post-training integer quantization with calibration stream.
4. **Edge Profiling**
   - Deploy quantized `.tflite` to Raspberry Pi, run latency benchmarks using `benchmark_runner.py` harness.
   - Record CPU usage, memory, and thermal data with `vcgencmd`.
5. **TensorFlow Lite Micro (MCU path)**
   - Distill baseline model to 1D TCN (<20k params) using knowledge distillation.
   - Apply CMSIS-NN friendly quantization (per-channel INT8) and export as `.cc` array via `xxd`.
6. **Monitoring**
   - Embed MQTT heartbeat messages containing prediction confidence and model hash.
   - Implement drift detection server-side comparing MAE over rolling windows; trigger retraining when drift >15%.

## Open Tasks
- [ ] Implement `scripts/export_onnx.py` for baseline + N-BEATS.
- [ ] Build calibration dataset cache and evaluation harness.
- [ ] Create Raspberry Pi systemd service for inference microservice.
- [ ] Document OTA update process for refreshing models on edge nodes.
