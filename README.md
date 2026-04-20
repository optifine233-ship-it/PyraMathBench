# PyraMathBench: Evaluating and Improving Mathematical Capability in Large Language Models

This repository contains the dataset and training code for our paper:

> **PyraMathBench: Evaluating and Improving Mathematical Capability in Large Language Models**  

## Overview

PyraMathBench (PMB) is a comprehensive hierarchical benchmark for evaluating the numerical-mathematical synergy of large language models (LLMs). It contains **32,505 questions** derived from **7,404 math word problems**, covering:

- **4 cognitive aspects**: Complex Reasoning, Understanding, Calculation, Numerical Parsing
- **14 subcategories** (e.g., Task Decomposition, Equation Solving, Formula Application, Unit Conversion, Numerical Recognition, etc.)
- **2 modalities**: text-only and multimodal tasks

We also propose two methods to address LLMs' weaknesses in tool-augmented mathematical reasoning:

- **SOLVE** (Smart Optimization & Learning-based VErsatile module): Enhances tool-call flexibility via fuzzy call recognition and IRT-based difficulty estimation to skip unnecessary tool calls.
- **IRPO** (Interactive Relative Policy Optimization): A reinforcement learning framework extending GRPO to jointly optimize the base policy and the tool-augmented policy across multi-round tool-calling scenarios.

## Repository Structure

```
.
├── PyraMathBench.json   # The PMB benchmark dataset
└── IRPO/                # IRPO training code
```

## Dataset

`PyraMathBench.json` contains all 32,505 questions. Each entry includes:

- The question text (and image reference for multimodal tasks)
- Subtask type and cognitive aspect label
- Reference answer
- Source math word problem ID (linking compositionally related subtasks)

Data sources: ASDiv, alg514, Dolphin 18K, SVAMP, TAT-QA, and MathVista.

## License

The dataset is released for research use only. Please refer to the licenses of the original source datasets (ASDiv, alg514, Dolphin 18K, SVAMP, TAT-QA, MathVista) for downstream usage constraints.
