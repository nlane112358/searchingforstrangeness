# searchingforstrangeness

<p align="center">
  <img src="https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white" alt="C++17" />
  <img src="https://img.shields.io/badge/LArSoft-ubana%20v08__00__00__92-0284c7" alt="LArSoft ubana v08_00_00_92" />
  <img src="https://img.shields.io/badge/NuMI-Runs%201%E2%80%935%20%7C%20FHC%20%26%20RHC-16a34a" alt="NuMI Runs 1–5 | FHC &amp; RHC" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-lightgrey" alt="License: MIT" /></a>
</p>

**MicroBooNE NuMI Strangeness Selection, Sparse Multi-Plane Imaging Pipeline, and Isolated Sparse-CNN Inference Runtime — Built for `ubana` / LArSoft.**

`searchingforstrangeness` is an analysis package inside a MicroBooNE `ubana` MRB development area. It turns reconstructed `art` events into neutrino-centred and full-detector `512 × 512` sparse `U/V/W` readout planes (`image::ImageFeatures`), executes multi-view `MinkowskiEngine` inference across an isolated subprocess boundary (`IASP v2` / `IAOK v1`), and writes `EventSelectionFilter` and `SubRun` analysis `TTree`s across NuMI Runs 1–5 (FHC and RHC) for both local `lar` jobs and `project.py` grid campaigns.

---

## Architecture & Process Boundary

1. **Event Selection, Analysis Tools & Sparse Imaging (`ImagePipeline/`, `SelectionTools/`, `AnalysisTools/`, `Products/`):**
   `ImageProducer` (`ImageProducer_module.cc`) applies `runtime/detector/badchannels.txt`, centres neutrino slices via `image::ImageCentring`, projects hits onto `512 × 512` planes via `image::ImageWindowGeometry`, labels truth pixels with the 16-class `image::SemanticClassifier`, and emits `imageprod:CroppedWindow` and `imageprod:FullWindow` collections of `image::ImageFeatures`. `EventSelectionFilter` (`EventSelectionFilter_module.cc`) runs `selection::NeutrinoSelection` and modular `analysis::AnalysisToolBase` tools (`DefaultAnalysis`, `SignalAnalysis`, `EventWeightAnalysis`, `ImageAnalysis`, `TruthAnalysis`), writing `TFileService` analysis files (`nu_selection.root`, `nu_selection_data.root`, `fullchain_nuselection_hist.root`) with `*_slim` variants when skipping inference.
2. **Isolated Sparse-CNN Inference Runtime (`InferenceProducer` + `runtime/inference/`):**
   To keep PyTorch and `MinkowskiEngine` outside the C++17 `art` process, `InferenceProducer` (`InferenceProducer_module.cc`) validates a `U/V/W` `image::ValidatedPlaneTriplet` and spawns `runtime/scripts/inference_wrapper.sh` → `runtime/inference/infer_bin.py` via `posix_spawnp` (`image::InferenceProcess`). The parent and child exchange binary `IASP v2` requests and `IAOK v1` results (`image::InferenceProtocol` / `protocol.py`), running `SparseResNet2D` (`tiny`/`small`/`base`/`wide`) and `MultiViewSetClassifier` (`ViewAttentionPool` over `(u, v, w)` views) with `runtime/models/mink_binary/checkpoint_step0010000.pt`, and publishing `image::InferencePredictions` and `image::InferenceMetrics`.
3. **FHiCL Workflows, Grid Campaigns & Bookkeeping (`job/`, `xml/`, `scripts/`):**
   Production and development entry points under `job/` and `job/dev/` compose `run_redk2nu_{fhc,rhc}.fcl` (from sibling `ubana/redk2nu`), `run_imageprod.fcl`, `run_inferenceprod.fcl`, `run_nuselection*.fcl`, and `run_fullchain*.fcl`. Staged `project.py` campaign XMLs live in `xml/numi_run{1_fhc,2a_fhc,2b_rhc,3b_rhc,4a_rhc,4b_rhc,4c_fhc,4d_fhc,5_fhc}_campaign.xml` (legacy XMLs are archived under `reference/legacy_xml/`), alongside SAM-definition helpers in `scripts/` and `describe-definitions.sh`.

> **Note (Run 1 FHC):** `xml/numi_run1_fhc_campaign.xml` is the active test campaign and currently includes `beam`, `dirt`, `strangeness`, and `ext` only; `ext` is treated as FHC-era by temporary convention until a stricter filter definition is introduced, and that campaign skips inference, stopping at `imageprod -> run_nuselection_*_slim`.

---

## Rasterised Event Displays

Example three-plane (`U`, `V`, and collection `W`) rasterised event displays from the MicroBooNE signal and background samples. In each view, the horizontal axis is local wire coordinate and the vertical axis is local drift coordinate.

### Signal Sample — Run 6981, Subrun 33, Event 1681

<table>
  <tr>
    <td align="center">
      <img src="assets/microboone-signal-event-r6981-s33-e1681-u.png" alt="Signal event 1681 (run 6981, subrun 33) — U induction plane" width="340" /><br />
      <sub><code>U</code> induction plane</sub>
    </td>
    <td align="center">
      <img src="assets/microboone-signal-event-r6981-s33-e1681-v.png" alt="Signal event 1681 (run 6981, subrun 33) — V induction plane" width="340" /><br />
      <sub><code>V</code> induction plane</sub>
    </td>
  </tr>
  <tr>
    <td colspan="2" align="center">
      <img src="assets/microboone-signal-event-r6981-s33-e1681-w.png" alt="Signal event 1681 (run 6981, subrun 33) — collection W plane" width="480" /><br />
      <sub>Collection <code>W</code> plane</sub>
    </td>
  </tr>
</table>

### Background Sample — Run 6991, Subrun 58, Event 2937

<table>
  <tr>
    <td align="center">
      <img src="assets/microboone-background-event-r6991-s58-e2937-u.png" alt="Background event 2937 (run 6991, subrun 58) — U induction plane" width="340" /><br />
      <sub><code>U</code> induction plane</sub>
    </td>
    <td align="center">
      <img src="assets/microboone-background-event-r6991-s58-e2937-v.png" alt="Background event 2937 (run 6991, subrun 58) — V induction plane" width="340" /><br />
      <sub><code>V</code> induction plane</sub>
    </td>
  </tr>
  <tr>
    <td colspan="2" align="center">
      <img src="assets/microboone-background-event-r6991-s58-e2937-w.png" alt="Background event 2937 (run 6991, subrun 58) — collection W plane" width="480" /><br />
      <sub>Collection <code>W</code> plane</sub>
    </td>
  </tr>
</table>

---

## Quickstart

This is not a standalone package: it requires a MicroBooNE/LArSoft container, CVMFS products, an MRB area (`e17:prof`), and a `ubana` checkout (`tags/v08_00_00_92`) with sibling `redk2nu`. See [INSTALL.md](INSTALL.md) for the full GPVM setup sequence.

### 1. Clone & Build Inside `ubana`

```bash
# Inside srcs/ubana/ubana of a configured MCC9 MRB area (see INSTALL.md)
git clone https://github.com/njlane314/searchingforstrangeness.git
cd searchingforstrangeness

# Enable only searchingforstrangeness and redk2nu in srcs/ubana/ubana/CMakeLists.txt,
# then build with mrb (or the local checkout helpers .setup.sh and .build.sh)
source .setup.sh
source .build.sh
```

### 2. Local Jobs, Validation & Grid Submission

Run jobs from the repository root so relative `runtime/` paths (such as `runtime/detector/badchannels.txt` and `runtime/models/mink_binary/checkpoint_step0010000.pt`) resolve cleanly.

```bash
# 1. Single-process full chain (imageprod -> inferenceprod -> nuselection)
lar -c job/run_fullchain.fcl -s reco_input.root

# 2. Staged local execution (image production, inference, or slim selection)
lar -c job/run_imageprod.fcl -s reco_input.root
lar -c job/run_inferenceprod.fcl -s imageprod_output.root
lar -c job/run_nuselection_slim.fcl -s imageprod_output.root

# 3. Dev campaign validation and SAM-definition inspection (see USAGE.md)
./scripts/validate-campaign.sh --workflow mc
./scripts/campaign-jobs.sh
./describe-definitions.sh

# 4. Submit and monitor a staged grid campaign (after refreshing tarball with ./.tar.sh)
project.py --xml xml/numi_run1_fhc_campaign.xml --stage beam --submit
project.py --xml xml/numi_run1_fhc_campaign.xml --stage beam --check
```

---

## Documentation

- [INSTALL.md](INSTALL.md): GPVM container, MRB area, minimal `ubana` `CMakeLists.txt`, and build steps.
- [USAGE.md](USAGE.md): Production and `job/dev/` FHiCL entry points, local `.local.sh` workflows, outputs, and grid submission.
- [SAMPLES.md](SAMPLES.md): Good-runs SAM-definition mappings and creation commands across runs.
- [scripts/README.md](scripts/README.md): Source SAM definitions, shard-pair tooling, and campaign-counting helpers.
- `reference/`: Archived legacy XMLs (`reference/legacy_xml/`) and plain-text copies of external batch tools.
- [LICENSE](LICENSE): MIT License terms.

Project-authored documentation, diagnostics, comments, and identifiers use British English; upstream API names, data formats, legal titles, and verbatim files under `reference/` keep their original spellings.
