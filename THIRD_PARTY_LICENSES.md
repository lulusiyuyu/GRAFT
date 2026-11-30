# Third-party software

The [MIT License](LICENSE) covers GRAFT's own code, including the MQSA-TED reimplementation and our baseline integration code. The upstream implementations are downloaded to a local checkout at the pinned versions listed in the [baseline guide](baselines/README.md). Obtain and use them under the upstream terms.

- RecBole 1.2.0 supplies the five built-in baselines through pip. The HM4SR compatibility plan also supplies a RecBole sequential configuration. See the [RecBole MIT license](LICENSES/RecBole.txt).
- The UniSRec integration includes code adapted from the original implementation. See the [UniSRec MIT license](LICENSES/UniSRec.txt).
- The LLM-ESR patch modifies the pinned upstream implementation. See the [LLM-ESR MIT license](LICENSES/LLM-ESR.txt).
- The pinned ATHWE, DMMD4SR, HM4SR, MCD4SR, SGP4SR, TedRec, TMMSRec, and WEARec upstream model repositories have no general license file. The fetch script obtains their model files directly from their repositories. The HM4SR, MCD4SR, TedRec, TMMSRec, and WEARec plans apply local edits to the versions in each reader's checkout.

The Qwen3-VL-Embedding-8B weights are available from [Qwen](https://huggingface.co/Qwen/Qwen3-VL-Embedding-8B) under Apache-2.0. Dataset and feature access follows the terms of the original providers in the [data guide](data_prep/README.md).
