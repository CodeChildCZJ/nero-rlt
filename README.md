# nero-rlt — RLT extension for real NERO arms

RL-Token plus a reference-conditioned online actor-critic, wrapped around a frozen NERO `pi0.5` policy.
Built as an independent optional extension on top of **NeroStack (`realstack`)** — zero dependency on Loom or ROS.

This is a fork of the SO-101 `so101-pi05-rlt` implementation (Apache-2.0, see `NOTICE`), generalized to the NERO
8-dim deg/mm contract. Defaults follow the reference recipe; behaviours from the paper
(*RL Token: Bootstrapping Online RL with Vision-Language-Action Models*, arXiv 2604.23073) are configurable switches.

## Architecture

```text
Robot host (Windows / Linux)                             GPU host (loopback :18505 via SSH tunnel)
NeroStack realstack ControlLoop (safety chain,           nero_rlt.server
  HOLD/FAULT, leader-mirror t/b takeover, 30%,             ├─ frozen pi0.5 *_serve config -> H30 reference
  streaming backend, RunRecord)                            ├─ frozen RL-token encoder (GPU)
  ├─ realstack rlt-collect -> DAgger + 1/2/f RLT keys      ├─ per-phase learner: residual|direct actor, twin Q, TD3
  └─ realstack rlt         -> RltPolicyClient (C-step)     ├─ replay jobs: JPEG upload -> encode -> stride-2 windows
                              + RltKeySource + RltRecorder └─ checkpoint history
```

## Installation

Install `nero-stack` and `nero-rlt` into the same Python environment (works from any checkout path):

```sh
pip install --no-build-isolation -e /path/to/NeroStack
pip install --no-build-isolation -e /path/to/nero-rlt
```

On the GPU server, also install the server dependencies (`torch`, `einops`) in your OpenPI/RLT environment.

## Usage

Once both packages are installed, unified DAgger + RLT collection and RLT inference work directly via `realstack`
(or via the `nero-rlt-collect` / `nero-rlt` entry points) from any working directory:

```sh
# 1. Unified DAgger + RLT collection against a normal VLA server (no RLT service needed):
python -m realstack rlt-collect g1 --host <vla-host> --port <vla-port>

# 2. Import labelled RunRecords into deferred replay spools:
python -m nero_rlt.import_runrecord prefill <run-dirs...> --out labels.json
python -m nero_rlt.import_runrecord spool --labels labels.json --out <spool-root>

# 3. RLT online / evaluation episodes (after opening an SSH tunnel to the RLT service):
ssh -N -L 18505:127.0.0.1:18505 <user>@<gpu-host>
python -m realstack rlt --mode held-shadow
python -m realstack rlt --mode warmup
python -m realstack rlt status
python -m realstack rlt bootstrap insert
python -m realstack rlt activate insert
python -m realstack rlt --mode online
```

Environment overrides (optional):
- `NERO_RLT_RUNS_ROOT`: override default output directory for RLT runs (defaults to `<realstack runs>/rlt`).
- `NERO_STACK_ROOT`: point to an uninstalled `NeroStack` checkout if not installed via `pip`.

## Switches (server flags)

| | default | paper |
|---|---|---|
| actor | `--actor-mode residual`: bounded residual, zero-init | `--actor-mode direct`: full chunk output |
| learning | `--update-mode episode`: update barrier per episode | `--update-mode async`: background learner thread |
| RL phases | `--rl-phases all` (`grasp`, `insert`) | `--rl-phases insert` (critical phase only) |
| exploration | `--explore-scale 0` | `--explore-scale >0` |
| chunk | C10 | C10 |

## Tests

```sh
python -m pytest tests -q
```

- `tests/test_package_boundary.py`: enforces zero Loom/ROS coupling, zero hardcoded host paths/LAN IPs, and verifies
  `realstack rlt-collect` / `realstack rlt` plugin discovery from an arbitrary directory.
- `tests/test_e2e_realstack.py`: fake-hardware `realstack` loop + RLT bridge + mock service end-to-end.
- `tests/test_import_runrecord.py`, `tests/test_rlt_run_tags.py`, `tests/upstream/`: label import, tagging, and core RLT unit tests.
