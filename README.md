# 📜 BridgeAncient: Disentangling Meaning from Form between Ancient and Modern Chinese

<div align="center">

[![SAE Corpus](https://img.shields.io/badge/HuggingFace-SAE%20Corpus-yellow)](https://huggingface.co/datasets/Myra8311/SAE-TrainAncient)
[![Dataset](https://img.shields.io/badge/Dataset-BridgeAncient-success)](#-dataset-statistics)
[![Interpretability](https://img.shields.io/badge/Method-SAE%20Intervention-blueviolet)](#-interpretability-sae-guided-subspace-interchange)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

</div>

## 📖 Introduction

**BridgeAncient** is a diagnostic benchmark designed to disentangle **cross-temporal semantic sharing** from **surface-form continuity and lexical overlap** between ancient Chinese and modern Chinese.

Although ancient and modern Chinese share the same writing system, centuries of linguistic evolution have created systematic divergences in lexicon, syntax, and discourse marking. Evaluating cross-temporal semantic representations therefore faces a core challenge:
1. **Surface-Form Confounding:** Synonymous ancient–modern pairs often share many characters, making it difficult to separate genuine semantic correspondence from lexical overlap or pretraining memorization.
2. **Causal Verification:** Observing correlated feature activations across eras does not prove that shared internal representations causally drive model predictions.

To address this, BridgeAncient decouples **register**, **semantic state**, and **surface overlap** through a $2 \times 2 \times 2$ factorial counterfactual design paired with a unified modern Chinese binary-choice readout.

<div align="center">
  <img src="figure/BridgeAncient1.jpg" width="90%" alt="BridgeAncient Overview">
  <br>
  <em>Figure 1: Overview of the BridgeAncient benchmark and the three-stage sparse autoencoder intervention framework.</em>
</div>

## 📂 Dataset Statistics

Curated from public-domain historical chronicles in the *Twenty-Four Histories*, their modern translations, and parallel corpora, **BridgeAncient** comprises **2,014 validated sentence groups** spanning five grammatical and discourse phenomena:

| Phenomenon | Linguistic Focus |
| :--- | :--- |
| **Negation Scope** | Propositional validity (polarity) and negation expression |
| **Quantifier Scope** | Universal vs. non-universal quantification, quantifier–negation interaction, and distributive vs. collective readings |
| **Tense and Aspect** | Event realization, temporal order, past experience, and ongoing states |
| **Causality & Conditionality** | Hypothetical condition vs. established cause, and explicit causal marking vs. unmarked juxtaposition |
| **Contrast & Concession** | Explicit contrastive or concessive markers vs. unmarked juxtaposition |

### 🔀 Data Design & Partitions

* **Factorial Counterfactual Design:** Each group contains **8 Simplified Chinese variants** crossing era (Ancient `C` / Modern `M`), opposing semantic states (`s0` / `s1`), and surface form (Original `o` / Paraphrase `p`), while holding non-focal entities and context constant. Within each group, cross-temporal donors are paired across semantic states (`S0` / `S1`) and high/low focal lexical overlap (`H` / `L`), evaluated via a unified counterbalanced binary-choice question.
* **Zero-Leakage Splits:** All groups are clustered by **source work, volume, and cognate text** prior to partitioning to ensure zero source-cluster overlap:

| Split | Groups | Role |
| :--- | :---: | :--- |
| **Discovery** | 806 | Feature localization and source-era attribution |
| **Development** | 402 | Readout validation and SAE functional fidelity verification |
| **Test** | 806 | Cross-temporal causal intervention and model evaluation |

## 📝 Data Example

The **Quantifier Scope** group `BA-D01-0045-P01` in [the test split](data/test/variants.jsonl) varies semantic state and wording while keeping the referents and predicate fixed. The table shows the suffix of each `variant_id`.

| Variant | Register | Semantic State | Surface Form | Text |
| :--- | :---: | :---: | :---: | :--- |
| `C0A` | Ancient | $s_0$ (Non-universal) | Original | 必、唐卿非皆通篆籀。 |
| `C1A` | Ancient | $s_1$ (Universal) | Original | 必、唐卿皆通篆籀。 |
| `C0B` | Ancient | $s_0$ (Non-universal) | Paraphrase | 必、唐卿之中，有不通篆籀者。 |
| `C1B` | Ancient | $s_1$ (Universal) | Paraphrase | 必、唐卿之中，未有不通篆籀者。 |
| `M0A` | Modern | $s_0$ (Non-universal) | Original | 邵必和苏唐卿并非都精通篆籀。 |
| `M1A` | Modern | $s_1$ (Universal) | Original | 邵必和苏唐卿全部精通篆籀。 |
| `M0B` | Modern | $s_0$ (Non-universal) | Paraphrase | 邵必和苏唐卿中，有不精通篆籀的。 |
| `M1B` | Modern | $s_1$ (Universal) | Paraphrase | 邵必和苏唐卿中，没有不精通篆籀的。 |

* **Unified Readout Question:** 就题中所指的对象而言，所述情况的覆盖范围如何？
* **Binary Options (`A0` order):** `A` ($s_0$): 有对象不符合所述情况 | `B` ($s_1$): 适用于全部对象

## 🧠 Interpretability: SAE-Guided Subspace Interchange

Alongside BridgeAncient, we introduce a **TopK Sparse Autoencoder (SAE)-guided, dual-site, residual-preserving subspace interchange** framework. After identifying and freezing Top-$K$ ($K=32$) attributed features in the source era, we interchange only those sparse coordinates at the **focal-end** and **text-end** tokens while preserving unselected coordinates and the recipient reconstruction error.

<div align="center">
  <img src="figure/Figure_4.jpg" width="85%" alt="Cross-Temporal Interchange Cases">
  <br>
  <em>Figure 2: Representative Layer 14 Top-32 cross-temporal interchange cases showing bidirectional low-overlap flips (1a, 1b), surface-form modulation (2), and order-sensitive discourse boundaries (3).</em>
</div>

### 📈 Key Observations

* **Meaning-Driven Middle-Layer Transfer:** Compact middle-layer sparse subspaces make a measurable causal contribution to bidirectional transfer even under low lexical overlap (`S1-L`), generalizing across base, post-trained, and domain-adapted LLMs.
* **Phenomenon-Dependent Form Sensitivity:** Surface overlap acts as a phenomenon-dependent modulator—amplifying transfer on Quantifier Scope while leaving Negation Scope largely form-invariant.
* **Local Operators vs. Inter-Clausal Discourse:** At the tested dual sites, local logical operators (Negation, Quantifier, Tense & Aspect) exhibit consistently stronger cross-temporal transfer than inter-clausal discourse relations (Causality, Contrast).

## 🚀 Usage

### 1. SAE Training Corpus (Hugging Face)

The deduplicated and leakage-filtered ancient–modern Chinese parallel corpus used to train layer-wise TopK SAEs (77 retained classical works, 435,147 parallel lines) is hosted on Hugging Face:

[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-SAE--TrainAncient-yellow)](https://huggingface.co/datasets/Myra8311/SAE-TrainAncient)

For SAE training, download the `SAE-T/` directory from Hugging Face and place it at the repository root.

### 2. BridgeAncient Benchmark (GitHub)

[`data/`](data/) contains the `discovery`, `dev`, and `test` splits. Each split includes three JSONL files.

- `records.jsonl` contains sentence groups and their linguistic phenomena.
- `variants.jsonl` contains the ancient and modern sentences, their semantic states, and focal evidence spans.
- `readouts.jsonl` contains the evaluation questions and answer choices.

Join readouts to variants on `variant_id`. The `A0` suffix in `readout_id` maps `state` 0 to option A and `state` 1 to option B. The `A1` suffix reverses that order.

> *Note:* Because counterfactual variants intentionally modify propositional or discourse states for diagnostic control, modified sentences serve solely as linguistic test items rather than authoritative historical records or translations.

### 3. Code

- [`Feature Analysis/`](Feature%20Analysis/) contains the metrics for SAE feature sensitivity and cross-era alignment. From `Feature Intervention/`, run `python -m feature_analysis.observational_l14` with `prepare`, then `extract --model` for each Qwen model, then `metrics`.
- [`Feature Intervention/`](Feature%20Intervention/) contains corpus preparation, SAE training, feature localization, and causal intervention evaluation. With local model and SAE checkpoints and a completed Discovery feature selection for both Qwen models, run the test evaluation from the repository root. Replace the two IDs with your completed selection ID and a new run ID.

```bash
bash "Feature Intervention/run_test.sh" data discovery_selection_id new_run_id
```
