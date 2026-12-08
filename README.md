# RLTune

RLTune audits offline policy comparisons from coarsened rewards in a small, known simulator. It bounds the original expected return difference, returns explicit reward tables when the ordering can reverse, and suggests an archived episode score to retrieve.

The benchmark runs on CPU and generates all traces locally. The reference machine is an Apple M1 with 8 GiB RAM.

## Install and run

Use Python 3.11–3.14. From a checkout, install the locked research dependencies with `uv sync --frozen --extra report`. For a library installation, use `python -m pip install .` and include `.[report]` for figure generation. Installation may download dependencies. The following runs work offline after installation.

```sh
uv run --offline --no-sync rltune audit examples/fork-archive.json --policies examples/fork-policies.json
uv run --offline --no-sync rltune reproduce fork
uv run --offline --no-sync rltune diagnose
```

The sample compares a left and a right route. The original return gap can range from −0.60 to +0.40 before retrieval. Two scores settle it at +0.32. Supply your own archive and policy table using the [input format](docs/archive-v1.md).

```python
from rltune import audit, read_archive, read_policies
from rltune.model import load_json

archive = read_archive(load_json("examples/fork-archive.json"))
policies = read_policies(load_json("examples/fork-policies.json"), archive)
result = audit(archive, policies)
print(result.as_dict(archive.reward_shape))
```

## Reproduce the benchmark

```sh
uv run --offline --no-sync rltune report research/held-out --output runs/figures
uv run --offline --no-sync rltune study --config research/protocol.json --split development --output runs/new-development
uv run --offline --no-sync rltune study --config research/protocol.json --split held-out --freeze research/freeze.json --output runs/new-held-out
uv run --offline --no-sync python -m unittest discover -s tests -v
```

The analysis checks the checksum and registered instance grid before plotting. See the [research report](research/report.md) and [plan](plan.md). Cite this release using [CITATION.cff](CITATION.cff). The software is available under the [MIT License](LICENSE).
