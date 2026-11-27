# Changelog

All notable changes to this project will be documented in this file.

[bug-fix]: https://img.shields.io/badge/BUG%20FIX-blue
[new-feature]: https://img.shields.io/badge/NEW%20FEATURE-brightgreen
[new-release]: https://img.shields.io/badge/NEW%20RELEASE-orange

## ![new-release] 2026-11-26

### Released `vlm2vec-for-pyserini` v0.3.0 (PyPI package).
- Supports `transformers>=5.22.2,<6`, so it can be installed alongside Pyserini. transformers 4.x is no longer supported.
- `flash-attn` is now optional: install `vlm2vec-for-pyserini[flash]` to reproduce the published 2CR numbers exactly.
- Phi-3-V, LLaVA-NeXT and ColPali backbones don't work with transformers 5 yet.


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
