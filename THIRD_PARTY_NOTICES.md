# Third-party notices

This project contains code derived from START, including its LibCity-based framework. The inherited `LICENSE` is reproduced without removing or changing the original copyright notice: Copyright (c) 2022 aptx1231, MIT License.

Reference: Jiawei Jiang, Dayan Pan, Houxing Ren, Xiaohan Jiang, Chao Li, Jingyuan Wang. *Self-supervised Trajectory Representation Learning with Temporal Regularities and Travel Semantics*. ICDE 2023. https://arxiv.org/abs/2211.09510 . Upstream: https://github.com/aptx1231/START . The inherited README is preserved at `docs/START_UPSTREAM_README.md`; it describes START, not new TMG-TRL claims.

The source tree also includes local modifications and new experimental drivers for text alignment, local supervision and downstream evaluation. Source origins and path-only release changes are listed in `docs/SOURCE_MANIFEST.json`. This release retains the inherited MIT license; it does not assign a fabricated copyright owner to the new work.

PyTorch, NumPy, SciPy, pandas, scikit-learn, Transformers and sentence-transformers are separately installed dependencies, not redistributed model assets. Their licenses apply independently. The pretrained text model and its tokenizer must be obtained under the model provider's terms.

Dataset and road-map licenses are not granted by this code license. No trajectory records, OSM extracts, user identities or pretrained weight files are included. Source attribution is not a substitute for the data provider's access/distribution permission.
