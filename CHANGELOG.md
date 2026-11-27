# Changelog

All notable changes to this project will be documented in this file.

[bug-fix]: https://img.shields.io/badge/BUG%20FIX-blue
[new-feature]: https://img.shields.io/badge/NEW%20FEATURE-brightgreen
[new-release]: https://img.shields.io/badge/NEW%20RELEASE-orange

## ![new-release] 2026-11-26

### Released `vlm2vec-for-pyserini` v0.3.0 (PyPI package).
- **transformers 5**: requires `transformers>=5.22.2,<6`, so the package installs alongside current Pyserini (`transformers>=5,<6`). transformers 4.x is no longer supported.
- **Embeddings preserved**: VLM2Vec-V2.0 embeddings are bit-identical to v0.2.0 (transformers 4.51.3) on CPU, and GPU page embeddings for VLM2Vec-V2.0 and gme-Qwen2-VL-2B match Pyserini's prebuilt indexes (mean cosine ≥0.998); spot-checked 2CR scores on two ViDoRe datasets are within 0.004 of the published numbers.
- **Ported backbones**: Qwen2-VL, Qwen2.5-VL, both token-selection variants, and the LamRA wrappers. Phi-3-V, LLaVA-NeXT and ColPali are not ported and don't load on transformers 5.
- **Optional extras**: `flash-attn` and `decord` are no longer installed by default. Use `pip install "vlm2vec-for-pyserini[flash]"` to reproduce the published 2CR numbers exactly (without it the Qwen2-VL backbones use SDPA), and `[video]` for video inputs.
- **Packaging**: backbones are imported lazily, so one backbone failing to import no longer breaks the whole package; `pytrec-eval` replaced by `pytrec-eval-terrier` (same `pytrec_eval` module, prebuilt wheels).


## ![bug-fix] 2026-01-11

### Released v2.1.0.
- **Bug fixed**: Resolved several issues from previous versions.


## ![bug-fix] 2025-11-03
- Fixed the issue in ```ViDoSeek-page``` and ```MMLongBench-page```. More details in this [issue](https://github.com/TIGER-AI-Lab/VLM2Vec/issues/167).


## ![new-release] 2025-08-08
- Release the raw video files [here](https://huggingface.co/datasets/TIGER-Lab/MMEB_Raw_Video). Please note that raw videos are not required for MMEB evaluation — video frames are all you need. We provide the raw videos only in case they are useful for your own purposes. Please refer to our [main data repository](https://huggingface.co/datasets/TIGER-Lab/MMEB-V2) for more instructions.


## ![bug-fix] 2025-07-31
- Updated the MomentSeeker task by deduplicating some test cases. More details in this [issue](https://github.com/TIGER-AI-Lab/VLM2Vec/issues/123#issuecomment-3141653760).


## ![new-release] 2025-06-03

### Released v2.0.0.
- **Expanded Modality Support**: VLM2Vec now supports unified training and evaluation on three modalities: images, videos, and visual documents.
- **VLM2Vec v2**: Initial release of the V2 model and framework.
- **MMEB-v2 Benchmark**: Introduced a new comprehensive benchmark for evaluating performance across all supported modalities.


## ![new-release] 2025-02-11

### Released v1.1.0.
- Refactored the sub-batch splitting logic within GradCache and the VLM processor to simplify future extensions.
