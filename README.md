# <img src="assets/philosopher_icon.png" width="40" style="vertical-align: middle;"> HexLogicAgent: From Ambiguity to Verdict

Official implementation of **HexLogicAgent**, a logic-hexagon-guided multi-perspective agent for LLM logical reasoning. This repository evolves the earlier LogicAgent implementation with an updated reasoning pipeline and theoretical framing.

---

## Overview

HexLogicAgent addresses both logical and semantic complexity through a structured six-node logic hexagon:

- `S1` and `not_S1`
- `S2` and `not_S2`
- `U = S1 or S2`
- `Y = not_S1 and not_S2`

The agent builds a structured interpretation of the input, verifies the logic-hexagon relations, and uses reflective reasoning to obtain a final verdict.

## Framework

### HexLogicAgent pipeline

<p align="center">
  <img src="assets/fig3-pipeline.png" width="900" alt="HexLogicAgent pipeline">
</p>

### Theoretical foundation

<p align="center">
  <img src="assets/fig2-preliminaries.png" width="760" alt="Logic-hexagon theoretical foundation">
</p>

## Getting Started

### Installation

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd HexLogicAgent
poetry install
```

### LLM configuration

HexLogicAgent uses MetaGPT's OpenAI-compatible configuration. Copy the included template to your local MetaGPT configuration directory, then replace `YOUR_API_KEY`, `model`, and `base_url` with your own provider settings:

```bash
mkdir -p ~/.metagpt
cp metagpt/config/config2.yaml ~/.metagpt/config2.yaml
```

Never commit your populated `~/.metagpt/config2.yaml` or API keys.

### Run

Run one of the built-in benchmark datasets:

```bash
poetry run python3 main.py --dataset ProverQA
```

Available built-in prompt profiles are `ProntoQA`, `ProofWriter`, `FOLIO`, `RepublicQA`, and `ProverQA`. Use `--help` to inspect provider, output, concurrency, and prompt-directory options:

```bash
poetry run python3 main.py --help
```

## Data

The repository includes the NSA-LR development collection at `data/NSA-LR/dev.json`. It contains 1,500 examples with consecutive IDs `0` through `1499`: the original development split (`0`–`499`), followed by the easy split (`500`–`999`) and the medium split (`1000`–`1499`).

## Project Structure

```text
.
├── actions/       # Logic-hexagon reasoning stages
├── assets/        # Pipeline and theoretical-foundation figures
├── data/          # Benchmark data, including NSA-LR
├── metagpt/       # MetaGPT configuration templates and schemas
├── prompts/       # Default prompt templates
├── role/          # Agent orchestration
├── tools/         # Logic and evaluation utilities
├── utils/         # Data loading and result persistence utilities
└── main.py        # Main execution entry point
```

## License

This project is released under the [MIT License](LICENSE).

