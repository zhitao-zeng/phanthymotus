# DepthART decoder on JP6

The image installs one fixed K26 student graph and the aarch64 SelectiveScan-1 ABI under /opt/vision-depth. The same encoder, image geometry, restoration and per-route minimum serve URL and stream. MoGe is used only during training.

For an offline model install, copy the release models directory to perception/deploy/decoder_assets before the usual image build. A clean Git build can instead reconstruct exactly the same ONNX from the pinned DepthART Metric-S indoor checkpoint and fetch the pinned JP6.1 plugin. The installer checks both size and SHA-256. The camera grid and exporter roundoff reproduce the four frozen camera tensors, including original FP32 arithmetic. The reconstruction uses NumPy and Python's standard library.

On an Orin-compatible JP6.1 system, run bash perception/deploy/decoder_k26/prepare_image.sh BASE_IMAGE READY_IMAGE once before launching concurrent containers. This bakes the graph-specific FP16 plan into the inference image and bounds the TensorRT builder workspace at 256 MiB. Each inference process deserializes one local plan. A single unprepared container can also build its own plan on first use. The builder process exits before service inference. Graph and plugin SHA-256, TensorRT version, compute capability, build settings and serialized plan hash bind the cache entry.

The SelectiveScan implementation and its notices are under plugin_source. Its upstream revision is b307c123f19051e2d969960bba93ee3684874b90. Rebuild the plugin for SM87 with bash scripts/build_trt_plugin.sh orin-nx from that directory in a compatible PyTorch, CUDA and TensorRT development environment. The supplied binary is the baseline JP6.1 build. JP6 runtime and concurrent resource measurements require target validation.
