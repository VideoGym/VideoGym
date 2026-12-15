<div align="center">

# Can Video Generation Models Really Learn to Reason?

<p align="center">
  <a href="https://arxiv.org/abs/2612.19990"><img src="https://img.shields.io/badge/arXiv-2612.19990-B31B1B?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv:2612.19990"></a>
  <a href="https://huggingface.co/papers/2612.19990"><img src="https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-Paper-D99B26?style=flat-square" alt="Hugging Face Paper"></a>
  <a href="https://videogym.github.io/VideoGym/"><img src="https://img.shields.io/badge/Project-Website-2E5AA8?style=flat-square" alt="Project Website"></a>
  <br>
  <a href="https://huggingface.co/datasets/OpenMOSS-Team/VideoGym-Train"><img src="https://img.shields.io/badge/%F0%9F%A4%97_Dataset-VideoGym--Train-D99B26?style=flat-square" alt="VideoGym-Train"></a>
  <a href="https://huggingface.co/datasets/OpenMOSS-Team/VideoGym-Test"><img src="https://img.shields.io/badge/%F0%9F%A4%97_Benchmark-VideoGym--Test-D99B26?style=flat-square" alt="VideoGym-Test"></a>
  <a href="https://huggingface.co/OpenMOSS-Team/VideoGym-LTX-2.3"><img src="https://img.shields.io/badge/%F0%9F%A4%97_Model-VideoGym--LTX--2.3-D99B26?style=flat-square" alt="VideoGym-LTX-2.3"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-4B5563?style=flat-square" alt="License: Apache-2.0"></a>
</p>

[**Overview**](#overview) · [**Benchmark**](#benchmark) · [**Results**](#results) · [**Quick Start**](#quick-start) · [**Evaluation**](#evaluation) · [**Inference & Training**](#models) · [**Website**](#project-page) · [**Citation**](#citation)

</div>

---

<p>
  <img src="docs/assets/figures/fig1_generalization.png" alt="VideoGym seven-level generalization framework and pass-rate curves across Single-Step Group, Multi-Step Group, Overall, and Base Models" width="100%">
  <sub><b>Figure 1. VideoGym Overview and Main Results.</b> <b>(Top)</b> Given an initial image <i>I</i><sub>0</sub> and rules, a model generates a full solution video across seven generalization levels spanning <i>within</i> and <i>beyond</i> familiar task patterns: <i>In-Domain</i>, <i>Text Prompt Paraphrase</i>, <i>Vision Prompt Paraphrase</i>, and <i>Extrapolation</i> test a single trained task pattern, whereas <i>Composition</i>, <i>Cross-Task</i>, and <i>Cross-Benchmark</i> test rule combination, unseen rules in the same categories, and transfer to VBVR-Pro Bench. <b>(Bottom)</b> Full-video pass rates (under <i>Reference Length</i>, matching each reference video's frame count) of post-trained <b>VideoGym-LTX-2.3</b> versus four open-weights base models (dashed max: ≤ 1.22% on VideoGym-Test, ≤ 5.00% on VBVR-Pro Bench), reported <i>Overall</i> and by visual-execution group (<i>Single-Step Group</i> vs. <i>Multi-Step Group</i>). Within familiar patterns, post-training mainly helps the Single-Step Group while the Multi-Step Group drops near 0% under redrawn symbols and extrapolation; beyond familiar patterns, both groups collapse near 0%.</sub>
</p>

<a id="overview"></a>

## 🔎 Overview

**VideoGym** is an end-to-end open-source framework and benchmark suite for testing whether video generation models can **really learn to reason** through post-training (SFT and RLVR), or whether they merely fit familiar task patterns. A visual reasoning task gives an initial image <i>I</i><sub>0</sub>, rules, and a goal with the answer left unknown; a **visual reasoner** must work out valid intermediate states and a final answer across frames, combine separately mastered rules (`Composition`), and transfer to unseen rules in the same problem categories (`Cross-Task`).

<div style="overflow-x: auto;">

| Component | Scale | Role in VideoGym |
| :--- | :--- | :--- |
| **Task&nbsp;Synthesis** | 245,884&nbsp;videos | 246 procedural generators in [`data/`](data/) synthesizing (<i>I</i><sub>0</sub>, <i>P</i>) and 16 FPS reference videos (**VideoGym&#8209;Train**) |
| **Benchmark&nbsp;Suite** | 3,720&nbsp;questions | 7 generalization levels in [`evaluation/`](evaluation/): 3,220 **VideoGym&#8209;Test** (6 levels) and 500 **VBVR&#8209;Pro Bench** questions |
| **Full&#8209;Video&nbsp;Verifiers** | 8,880&nbsp;controls | Deterministic binary verifiers (incl. **Strict Verifier** for VBVR-Pro Bench): 100% control accuracy; 98.75% & 97.48% human agreement |
| **Models&nbsp;&&nbsp;Training** | 8&nbsp;models | 4 base & 4 post-trained rollout backends in [`inference/`](inference/), plus Diffusers SFT & Flow-GRPO RLVR in [`training/`](training/) |

</div>

<a id="benchmark"></a>

## 🎯 Benchmark & Full-Video Verification

### Task Groups & Seven Progressive Levels

VideoGym divides its 246 In-Domain tasks across 11 task families into two groups by rule-defined visual execution ("single-step" and "multi-step" describe visual execution rather than internal search depth or frame count):

<div style="overflow-x: auto;">

| Task&nbsp;Group | In&#8209;Domain | Rule-Defined Visual Execution |
| :--- | :--- | :--- |
| **Single&#8209;Step&nbsp;Group** | 132&nbsp;(53.66%) | Marks one fixed answer on an unchanging puzzle (e.g., N-Queens, Eulerian trail) or applies one simultaneous update; progressive stroke drawing never alters the puzzle state. |
| **Multi&#8209;Step&nbsp;Group** | 114&nbsp;(46.34%) | Executes sequential state transitions or chained transforms (e.g., Sokoban, mazes, Rush Hour, 3D net folding), where each stage updates the visual state for the next. |

</div>

<details>
<summary><b>View Figure 2 & In-Domain breakdown across all 11 task families</b></summary>
<br>

<p>
  <img src="docs/assets/figures/fig2_tasks.png" alt="Representative VideoGym tasks in the Single-Step Group and Multi-Step Group showing Input Image, Mid-Video Frame, and Final State" width="100%">
  <sub><b>Figure 2. Representative In-Domain Tasks in VideoGym.</b> Each column shows the input image <i>I</i><sub>0</sub> (top) and two ground-truth reference keyframes (mid-video and solved final state). <b>Single-Step Group (left)</b> marks one fixed answer on an unchanging scene: <i>N-Queens</i> places one non-attacking queen per open row, and <i>Eulerian Trail</i> traces every edge once from the green start node to the red goal node. <b>Multi-Step Group (right)</b> executes sequential state updates where each move alters the scene for the next: <i>Sokoban</i> moves the yellow agent to push the brown box onto the green target, <i>Rush Hour</i> slides blocking cars along their axes so the red car exits right, and <i>Cube Net Folding</i> folds five pip-marked flaps upward one crease at a time above the blue base into a closed cube.</sub>
</p>

Group membership across all seven levels (414 unique task templates and overrides covering all 744 level-by-task benchmark entries) is recorded in [`data/common/task_groups.json`](data/common/task_groups.json) and documented in [`evaluation/catalog/task_groups.md`](evaluation/catalog/task_groups.md).

<div style="overflow-x: auto;">

| Family | Single | Multi | Total | Representative Tasks & Domains |
| :--- | ---: | ---: | ---: | :--- |
| **Geometry** | 72 | 4 | **76** | Euclidean constructions, loci, projections, inversions, and chained transforms |
| **Next&nbsp;State&nbsp;Prediction** | 8 | 24 | **32** | Cellular automata, state machines, BFS frontiers, and discrete grid rollouts |
| **Spatial&nbsp;Navigation** | 0 | 31 | **31** | Mazes, keys/locks, bridges, portals, conveyors, and resource routing |
| **Rearrangement&nbsp;Game** | 0 | 23 | **23** | Bookshelf sorting, Hanoi, pancake flips, crane stacks, and buffer queues |
| **In&#8209;Context&nbsp;Learning** | 16 | 3 | **19** | Visual analogies, attribute progressions, set operations, and matrix rules |
| **Graph&nbsp;Theory** | 17 | 0 | **17** | Shortest paths, tree diameter, common ancestors, bridges, Eulerian trails, bipartiteness |
| **Dynamics&nbsp;Game** | 1 | 13 | **14** | Sokoban, Breakout, Snake, match-clear cascades, and Lemmings rollouts |
| **Constraint&nbsp;Grid** | 13 | 0 | **13** | N-Queens, Star Battle, Akari, Slitherlink, Shikaku, Nurikabe, Masyu, Yin-Yang |
| **Board&nbsp;Game** | 1 | 7 | **8** | Go capture search, Mancala, Gomoku, Lights Out, and knight tours |
| **Physics** | 1 | 6 | **7** | Multi-mirror ray tracing, elastic collisions, spill cascades, and gear trains |
| **Spatial&nbsp;3D** | 3 | 3 | **6** | Cube-net folding, polycube rotations, orthographic views, and cross-sections |
| **Total** | **132** | **114** | **246** | **11 families spanning static answers and sequential state transitions** |

</div>

</details>

Using disjoint evaluation seeds (5 questions per task across all levels, accompanied by a 4× 20-question-per-task expansion on `Extrapolation`, `Composition`, `Cross-Task`, and matched In-Domain source tasks, plus a 5-seed `pass@5` audit on `Composition` and `Cross-Task`), evaluation spans **seven progressive levels** defined relative to `VideoGym-Train`:

<div style="overflow-x: auto;">
<table>
  <thead>
    <tr>
      <th align="left">Level</th>
      <th align="right">Tasks</th>
      <th align="right">Questions</th>
      <th align="left">Evaluation Design (Relative to VideoGym-Train)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td colspan="4" align="left"><b>Within Familiar Task Patterns:</b> <i>Single trained task under unseen seeds, reworded text, redrawn symbols, or larger scale and boundary cases</i></td>
    </tr>
    <tr>
      <td><a href="evaluation/in_domain/catalog.py"><b>In&#8209;Domain</b></a></td>
      <td align="right">246</td>
      <td align="right">1,230</td>
      <td>Unseen problem instances within trained task patterns and parameter ranges</td>
    </tr>
    <tr>
      <td><a href="evaluation/prompt_paraphrase/README.md"><b>Text&nbsp;Prompt&nbsp;Paraphrase</b></a></td>
      <td align="right">246</td>
      <td align="right">1,230</td>
      <td>Synonymous instruction rewrites on the exact same 1,230 In&#8209;Domain problems</td>
    </tr>
    <tr>
      <td><a href="evaluation/prompt_paraphrase/vision_prompt_paraphrase/README.md"><b>Vision&nbsp;Prompt&nbsp;Paraphrase</b></a></td>
      <td align="right">33</td>
      <td align="right">165</td>
      <td>Redrawn visual symbols and prompt updates keeping the exact same problem and answer</td>
    </tr>
    <tr>
      <td><a href="evaluation/extrapolation/README.md"><b>Extrapolation</b></a></td>
      <td align="right">52</td>
      <td align="right">260</td>
      <td>Larger grids, objects, or steps (<b>29 Scale</b>) or unseen rule boundary cases (<b>23 Mechanism</b>)</td>
    </tr>
    <tr>
      <td colspan="4" align="left"><b>Beyond Familiar Task Patterns:</b> <i>Decisive reasoning tests across rule composition, unseen rules, and cross-suite transfer</i></td>
    </tr>
    <tr>
      <td><a href="evaluation/composition/README.md"><b>Composition</b></a></td>
      <td align="right">34</td>
      <td align="right">170</td>
      <td>Serial chaining or joint combination of 2–3 rules taught only in separate tasks</td>
    </tr>
    <tr>
      <td><a href="evaluation/cross_task/README.md"><b>Cross&#8209;Task</b></a></td>
      <td align="right">33</td>
      <td align="right">165</td>
      <td>Unseen tasks introducing new rules in the same 11 problem categories as training</td>
    </tr>
    <tr>
      <td><a href="evaluation/cross_benchmark/vbvr_pro/relations.toml"><b>Cross&#8209;Benchmark</b></a></td>
      <td align="right">100</td>
      <td align="right">500</td>
      <td>Transfer from VideoGym to the full <b>VBVR&#8209;Pro Bench</b> under full-video verification</td>
    </tr>
  </tbody>
</table>
</div>

### Deterministic Full-Video Verification

Every `VideoGym-Test` task pairs with a deterministic binary verifier, and we build a dedicated deterministic **Strict Verifier** covering all 100 `VBVR-Pro Bench` tasks. Both verifier suites accept alternative valid solutions and check three conditions: (1) **Valid Video Format & Initial-Frame Preservation** (`media_contract`: clean decoding, supported resolution, and unchanged initial frame, plus target 16 FPS frame rate and frame count on `VideoGym-Test`), (2) **Valid Intermediate Steps** (`whole_video_process`: valid transitions across frames without scene corruption, duplicated objects, or extra edits after solving), and (3) **Valid Final State** (`video_final_state`: solved ending matching the task goal). Verifiers reach **100% accuracy** across **8,880** constructed control videos (7,880 VideoGym-Test + 1,000 VBVR-Pro Bench), with **98.75%** (395/400) and **97.48%** (116/119; **100.00%**, 59/59, under Reference Length) agreement in blinded human audits.

<a id="results"></a>

## 📊 Key Findings

> **Main conclusion:** Current video generation models **cannot really learn to reason** through post-training alone: they replay familiar task patterns and remain **visual renderers** rather than **visual reasoners**. In LLMs and VLMs, next-token prediction over text, math, and code sees only prior context, forcing models to infer unstated steps and build reasoning priors that post-training can elicit. Standard video pretraining instead pairs clips with dense captions stating what happens from start to finish, training scene renderers with weak reasoning priors: the three matched open-weights base models score 0.00% pass@1 across `VideoGym-Test` (≤ 1.00% on `VBVR-Pro Bench`), and even the stronger 33B `MiniMax-H3` (conditioned on `Qwen3-VL-32B`) reaches only 0.84% across `VideoGym-Test` and 5.00% on `VBVR-Pro Bench`. After post-training on visual reasoning tasks (SFT, compositional continual SFT, or two-stage SFT + RLVR), models fit separate, pace-bound task templates *within familiar task patterns* while dropping near 0% *beyond familiar task patterns* across tested backbones and datasets, even when every component rule is solved at 100% accuracy alone. Building **visual reasoners** will likely require **large-scale pretraining on visual reasoning tasks**, paired with unified multimodal and step-by-step causal video architectures.

All models generate pass@1 videos directly from (<i>I</i><sub>0</sub>, <i>P</i>) without external LLM/VLM prompt rewriting.

### 1. Within Familiar Task Patterns: Static Gains, Pace Memorization & Visual Symbol Dependence

Evaluating **VideoGym-LTX-2.3** against all four open-weights base models (`LTX-2.3`, `Wan2.2-I2V-A14B`, `Wan2.2-TI2V-5B`, and `MiniMax-H3`):

<div style="overflow-x: auto;">

| Model / Level | Duration | Questions | Overall | Single&#8209;Step | Multi&#8209;Step |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Matched&nbsp;Base&nbsp;Models&nbsp;(all&nbsp;3) | Reference&nbsp;Length<sup>*</sup> | 3,220 | 0.00% | 0.00% | 0.00% |
| MiniMax&#8209;H3&nbsp;(Base,&nbsp;In&#8209;Domain) | Reference&nbsp;Length<sup>†</sup> | 1,230 | 0.89% | 1.67% | 0.00% |
| VideoGym&#8209;LTX&#8209;2.3&nbsp;·&nbsp;In&#8209;Domain | Fixed&nbsp;Length&nbsp;(81&nbsp;frames) | 1,230 | 32.20% | 47.58% | 14.39% |
| **VideoGym&#8209;LTX&#8209;2.3&nbsp;·&nbsp;In&#8209;Domain** | **Reference&nbsp;Length** | 1,230 | **56.34%** | **70.45%** | **40.00%** |
| VideoGym&#8209;LTX&#8209;2.3&nbsp;·&nbsp;Text&nbsp;Prompt&nbsp;Paraphrase | Reference&nbsp;Length | 1,230 | 52.60% | 65.15% | 38.07% |
| VideoGym&#8209;LTX&#8209;2.3&nbsp;·&nbsp;Vision&nbsp;Prompt&nbsp;Paraphrase | Reference&nbsp;Length | 165 | 28.48% | 49.47% | **0.00%** |
| VideoGym&#8209;LTX&#8209;2.3&nbsp;·&nbsp;Extrapolation | Reference&nbsp;Length | 260 | 25.77% | 52.00% | **1.48%** |

</div>

<sub><sup>*</sup>`LTX-2.3`, `Wan2.2-I2V-A14B`, and `Wan2.2-TI2V-5B` also score 0.00% across all 1,230 Fixed Length (81-frame) In-Domain questions. <sup>†</sup>Across all 3,220 `VideoGym-Test` questions, `MiniMax-H3` scores 0.84% overall (≤ 1.22% per split; 0.00% on `Composition` and `Cross-Task`).</sub>

- **Pace memorization & training dynamics (`Fixed Length` vs. `Reference Length`, Epochs 2–10):** Every task can finish legally within 81 frames by stepping faster or holding the final state still, yet switching from Reference Length to Fixed Length (81 frames) cuts In-Domain accuracy from 56.34% to 32.20%, drops 17 solved tasks from 100% to 0%, and more than doubles invalid-process failures among final-state passes (21.07% → 44.23%). Shorter budgets trigger illegal multi-object moves, while longer ones cause post-solution over-editing. Across epochs 2–10, no generalization level peaks early and degrades later (ruling out late-epoch overfitting), while longer training deepens pace dependence (widening the Reference-vs.-Fixed gap from 15.0 to 24.1 pp overall, and more than fivefold from 5.09 to 25.61 pp in the Multi-Step Group).
- **Text robustness vs. visual symbol dependence (`Prompt Paraphrase`):** Rewording instructions retains 90.76% of solved In-Domain questions (52.60% vs. 56.34%; 60.00% vs. 60.61% on the 33-task matched subset) because the frozen Gemma 3 encoder maps synonyms to the same template, making the text prompt act mainly as a task selector. Redrawing visual symbols (`Vision Prompt Paraphrase`) alters pixel-level Video VAE inputs and cuts accuracy from 60.61% to 28.48% (72.63% → 49.47% in the Single-Step Group; **44.29% → 0.00%** across all 14 Multi-Step Group tasks, with paired retention flat around 45% across epochs 2–10).
- **Scale & boundary cases (`Extrapolation`):** Across all 52 tasks, accuracy drops from 60.38% on matched In-Domain sources to 25.77% (52.00% Single-Step vs. 1.48% Multi-Step). On 100%-solved In-Domain source tasks, `Scale Extrapolation` reaches 80.00% in the Single-Step Group yet collapses to **0.00% across all 20 Multi-Step Scale tasks** (staying 0.00% at 20 questions/task; merging and dropping books mid-video even with extra frames). Meanwhile, `Mechanism Extrapolation` drops 100%-solved Single-Step sources to 55.00% (5.71% across Multi-Step Mechanism tasks), exposing visual shortcuts when boundary cases reverse familiar training trends (e.g., drawing height 6 instead of 2 on decreasing *Size Sequence* `8, 6, 4 → 2`).

<details>
<summary><b>View Figures 3–5: Pace memorization & training dynamics, Prompt Paraphrase, and Extrapolation rollouts</b></summary>
<br>
<p>
  <img src="docs/assets/figures/fig3_duration.png" alt="Pace memorization under a fixed 81-frame budget and training dynamics across epochs 2-10 for VideoGym-LTX-2.3" width="100%">
  <sub><b>Figure 3. Pace Memorization Under Fixed Length and Training Dynamics Across Epochs 2–10.</b> Evaluation of post-trained <b>VideoGym-LTX-2.3</b> on VideoGym-Test. <b>(a) Pace memorization under a fixed 81-frame budget.</b> Although 81 frames suffices to complete every task legally by stepping faster or holding the solved state still, paired rollouts on the exact same input <i>I</i><sub>0</sub> fail in both directions compared with each problem's reference frame count (<i>Reference Length</i>): when 81 frames is shorter than training pace (<i>Inbox Priority Sort</i>: move one top card per step to stack 5 → 1), the model rushes via an illegal two-card move; when 81 frames is longer (<i>Symmetry Completion</i>: reflect green cells across the red axis and hold still), it finishes early and then over-edits four extra cells. <b>(b) Training dynamics across epochs 2–10.</b> Across intermediate checkpoints, no generalization level peaks early and degrades later, ruling out late-epoch overfitting: In-Domain accuracy rises steadily under both Reference Length and Fixed Length (while the gap between them widens from 15.0 to 24.1 pp as the model fits training pace), Extrapolation plateaus after epoch 4, and Composition and Cross-Task stay near 0% throughout.</sub>
</p>
<p>
  <img src="docs/assets/figures/fig4_paraphrase.png" alt="Post-trained VideoGym-LTX-2.3 rollouts on Multi-Step square maze and Single-Step shortest path across In-Domain, Text Paraphrase, and Vision Paraphrase" width="100%">
  <sub><b>Figure 4. Post-Trained Rollouts under Prompt Paraphrase: Text Robustness vs. Visual Symbol Dependence.</b> Rollouts from post-trained <b>VideoGym-LTX-2.3</b> on matched problems. <b>(a)</b> On Multi-Step <i>Square Maze</i>, Text Prompt Paraphrase passes cleanly, whereas Vision Prompt Paraphrase (diamond stations and linked rails on the same grid) cuts across an unlinked gap (0.00% pass rate across all 14 Multi-Step Vision Paraphrase tasks). <b>(b)</b> On Single-Step <i>Shortest Path</i>, redrawing circular nodes into square terminals still transfers, matching Single-Step Vision Paraphrase retention (65.22% of solved In-Domain problems retained).</sub>
</p>
<p>
  <img src="docs/assets/figures/fig5_extrapolation.png" alt="Post-trained VideoGym-LTX-2.3 Extrapolation rollouts across Single-Step Scale, Single-Step Mechanism, and Multi-Step Scale" width="100%">
  <sub><b>Figure 5. Post-Trained Rollouts under Extrapolation.</b> Rollouts from post-trained <b>VideoGym-LTX-2.3</b> comparing solved In-Domain source instances (left) against Reference Length Extrapolation instances (right). <b>(a)</b> Single-Step Scale (<i>Tree Path</i>, 10 → 16 nodes) transfers cleanly (80.00% pass rate across Single-Step Scale tasks with 100%-solved In-Domain sources). <b>(b)</b> Single-Step Mechanism (<i>Size Sequence</i>) fails on an unseen negative step (8, 6, 4 → 2), fading in height 6 by replaying upward training growth (55.00% pass rate across Single-Step Mechanism tasks with 100%-solved sources, succeeding mainly when training trends still apply). <b>(c)</b> Multi-Step Scale (<i>Bookshelf Sort</i>, 5 → 10 books) merges and drops books mid-video before copying the target (0.00% pass rate across all Multi-Step Scale tasks).</sub>
</p>
</details>

### 2. Beyond Familiar Task Patterns: Collapse on Rule Composition, Unseen Tasks & External SFT/RLVR

`Composition` combines 2–3 rules taught only in separate `VideoGym-Train` tasks on the same native canvas, so valid solutions must obey all combined rules (removing any component rule alters the valid answer). Multiplying component In-Domain pass rates per task predicts **60.8%** (∏<i>p<sub>i</sub></i>) under independent rule execution, yet post-trained `VideoGym-LTX-2.3` collapses across both groups even when every component task reaches **100%** In-Domain accuracy (across both 5 and 20 questions per task):

<div style="overflow-x: auto;">

| Component&#8209;Task&nbsp;Filter | Questions | Overall | Single&#8209;Step | Multi&#8209;Step |
| :--- | ---: | ---: | ---: | ---: |
| All&nbsp;Tasks&nbsp;(5&nbsp;questions/task) | 170 | **0.59%** | 0.00% | 1.00% |
| Components&nbsp;≥&nbsp;80% | 110 | **0.91%** | 0.00% | 2.00% |
| **Components&nbsp;=&nbsp;100%** | 60 | **1.67%** | **0.00%** | **10.00%** |
| All&nbsp;Tasks&nbsp;(20&nbsp;questions/task) | 680 | **1.32%** | 0.71% | 1.75% |
| Components&nbsp;≥&nbsp;80%&nbsp;(20&nbsp;questions/task) | 340 | **2.35%** | 0.45% | 5.83% |
| **Components&nbsp;=&nbsp;100%&nbsp;(20&nbsp;questions/task)** | 200 | **4.00%** | **0.62%** | **17.50%** |

</div>

<p>
  <img src="docs/assets/figures/fig6_composition.png" alt="Post-trained VideoGym-LTX-2.3 Serial Multi-Step and Joint Single-Step Composition failures despite 100% component In-Domain accuracy" width="100%">
  <sub><b>Figure 6. Post-Trained Rule Composition Fails Across Both Groups.</b> Rollouts from post-trained <b>VideoGym-LTX-2.3</b> comparing component In-Domain tasks solved at 100% accuracy (left) against Reference Length Composition (right; 1.00% pass rate across all 20 Multi-Step and 0.00% across all 14 Single-Step Composition tasks): <b>(a)</b> serial Multi-Step (<i>Conveyor Belt</i> + <i>Bridge Drop</i>) walks upward straight through a downward conveyor to bridge row 1 instead of row 6, and <b>(b)</b> joint Single-Step (<i>Subtree</i> + <i>Leaves</i>) overlays both templates into their union instead of ringing only leaf 8 inside the purple subtree.</sub>
</p>

To test whether `Composition` fails merely from seeing only single-rule videos during SFT, we continue full-DiT SFT from Epoch 10 (`+ Comp-SFT`, 3 epochs) on **8,800 new videos** across 11 Seen Composition tasks in five families mixed `1:2` with 17,600 `VideoGym-Train` replay videos:

<div style="overflow-x: auto;">

| Evaluation&nbsp;Slice&nbsp;(Reference&nbsp;Length) | Tasks&nbsp;(<i>n</i>) | Epoch&nbsp;10 | +&nbsp;Comp&#8209;SFT |
| :--- | ---: | ---: | ---: |
| In&#8209;Domain&nbsp;(2:1&nbsp;replay) | 246&nbsp;(1,230) | 56.34%&nbsp;(693) | 56.67%&nbsp;(697) |
| Seen&nbsp;Compositions | 11&nbsp;(55) | 0.00%&nbsp;(0) | **45.45%**&nbsp;(25) |
| Unseen&nbsp;Compositions&nbsp;(trained&nbsp;families) | 11&nbsp;(55) | 1.82%&nbsp;(1) | **18.18%**&nbsp;(10) |
| Unseen&nbsp;Compositions&nbsp;(other&nbsp;6&nbsp;families) | 12&nbsp;(60) | 0.00%&nbsp;(0) | **0.00%**&nbsp;(0) |
| **All&nbsp;Composition&nbsp;Tasks** | **34&nbsp;(170)** | **0.59%&nbsp;(1)** | **20.59%&nbsp;(35)** |
| Cross&#8209;Task | 33&nbsp;(165) | 0.61%&nbsp;(1) | **0.00%**&nbsp;(0) |

</div>

To verify whether different backbones, 5× per-task data scale, or two-stage SFT + RLVR shift this boundary, we evaluate `VideoGym-LTX-2.3` alongside **VBVR-Pro A14B** (SFT) and the matched 5B pair **VBVR-Pro 5B SFT** (Stage-1 SFT) and **VBVR-Pro 5B RLVR** (Stage-2 DanceGRPO/CPS RLVR), all trained on the 1.25M-video VBVR-Pro dataset across 250 tasks ([`relations.toml`](evaluation/cross_benchmark/vbvr_pro/relations.toml)):

<div style="overflow-x: auto;">
<table>
  <thead>
    <tr>
      <th align="left">Evaluation&nbsp;Level</th>
      <th align="right">VideoGym&#8209;LTX&#8209;2.3</th>
      <th align="right">VBVR&#8209;Pro&nbsp;A14B</th>
      <th align="right">VBVR&#8209;Pro&nbsp;5B&nbsp;SFT</th>
      <th align="right">VBVR&#8209;Pro&nbsp;5B&nbsp;RLVR</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td colspan="5" align="left"><i>Within Familiar Task Patterns (relative to each model's own training tasks)</i></td>
    </tr>
    <tr>
      <td>In&#8209;Domain</td>
      <td align="right">56.34%&nbsp;(693/1,230)</td>
      <td align="right">48.80%&nbsp;(122/250)</td>
      <td align="right">19.20%&nbsp;(48/250)</td>
      <td align="right">30.80%&nbsp;(77/250)</td>
    </tr>
    <tr>
      <td>Text&nbsp;Prompt&nbsp;Paraphrase</td>
      <td align="right">52.60%&nbsp;(647/1,230)</td>
      <td align="right">N/A</td>
      <td align="right">N/A</td>
      <td align="right">N/A</td>
    </tr>
    <tr>
      <td>Vision&nbsp;Prompt&nbsp;Paraphrase</td>
      <td align="right">28.48%&nbsp;(47/165)</td>
      <td align="right">20.00%<sup>†</sup>&nbsp;(5/25)</td>
      <td align="right">0.00%<sup>†</sup>&nbsp;(0/25)</td>
      <td align="right">4.00%<sup>†</sup>&nbsp;(1/25)</td>
    </tr>
    <tr>
      <td>Extrapolation</td>
      <td align="right">25.77%&nbsp;(67/260)</td>
      <td align="right">29.23%&nbsp;(57/195)</td>
      <td align="right">6.67%&nbsp;(13/195)</td>
      <td align="right">14.36%&nbsp;(28/195)</td>
    </tr>
    <tr>
      <td colspan="5" align="left"><b>Beyond Familiar Task Patterns:</b> <i>Rule composition, unseen rules &amp; cross-suite transfer</i></td>
    </tr>
    <tr>
      <td><b>Composition</b></td>
      <td align="right"><b>0.59%&nbsp;(1/170)</b></td>
      <td align="right"><b>0.00%&nbsp;(0/20)</b></td>
      <td align="right"><b>0.00%&nbsp;(0/20)</b></td>
      <td align="right"><b>0.00%&nbsp;(0/20)</b></td>
    </tr>
    <tr>
      <td><b>Cross&#8209;Task</b></td>
      <td align="right"><b>0.61%&nbsp;(1/165)</b></td>
      <td align="right"><b>0.00%&nbsp;(0/10)</b></td>
      <td align="right"><b>0.00%&nbsp;(0/10)</b></td>
      <td align="right"><b>0.00%&nbsp;(0/10)</b></td>
    </tr>
    <tr>
      <td><b>Cross&#8209;Benchmark</b></td>
      <td align="right"><b>4.60%&nbsp;(23/500)</b></td>
      <td align="right"><b>1.77%&nbsp;(57/3,220)</b></td>
      <td align="right"><b>0.68%&nbsp;(22/3,220)</b></td>
      <td align="right"><b>0.99%&nbsp;(32/3,220)</b></td>
    </tr>
  </tbody>
</table>
</div>

<sub>Reference Length pass@1; parentheses report (passed / total questions). Rows above Cross-Benchmark evaluate each model relative to its own training set (VideoGym-Test vs. VBVR-Pro Bench); Cross-Benchmark tests transfer to the other suite. <sup>†</sup>Unpaired task-level visual variants in VBVR-Pro Bench.</sub>

- **Separate task templates rather than composable rules (`Composition`, `pass@5` & `+ Comp-SFT`):** Unlike LLMs, which represent rules in a shared language space and generate step by step to check constraints, video DiTs bind each task to an isolated trajectory template and denoise all preset frames jointly. Requesting two trained rules together causes one template to override the other, both to collide into a visual union, or conflicting trajectories to collapse into illegal mid-video shortcuts (**94.74%**, 18/19, of Composition final-state passes fail full-video process verification). At 20 questions per task, **30 of 34** Composition tasks score 0% (7 of 10 on 100%-solved components), and frame-by-frame inspection of all nine passing videos out of 680 confirms every pass comes from downward-conveyor layout coincidence (5/20), untriggered second rules (2/20), or isolated 1/20 hits. Expanding test-time sampling fivefold across five seeds (seeds 10–14, 850 videos) leaves five-seed mean `pass@1` at **0.82%** (7/850) and lifts `pass@5` only to **1.18%** (2/170, with 32 of 34 tasks at 0%). Even training directly on 11 multi-rule Composition tasks (`+ Comp-SFT`) fits extra composite templates without teaching generalizable composition: Seen Compositions reach 45.45% (83.33% on the 6 non-geometry tasks, while the 5 seen geometry tasks reach 92.00% final-state accuracy yet skip construction strokes and score 0.00%), whereas 9 of 10 unseen passes in trained families come from two independent-rule tasks (*Polygon Side Step + Color Cycle* 5/5; *Bridge Drop + Arrow Gate* 4/5), leaving coupled, reversed-order, and 3-rule tasks at **1/45** and other families at **0.00%** (0/60).
- **Scaling task breadth builds a template library rather than rule understanding (`Cross-Task`):** Even in the strongest trained categories (78.9% In-Domain across 76 Geometry tasks and 84.7% across 17 Graph Theory tasks), accuracy drops to 1/50 and 0/10 on unseen rules over identical shapes and graphs (**0.61%** overall; **0.15%**, 1/660, at 20 questions per task via a single center-cell shading shortcut, with 32 of 33 tasks at 0%). Five-seed sampling (825 videos) adds **0/660** new passes across seeds 11–14, leaving five-seed mean `pass@1` at **0.12%** (1/825) and `pass@5` unchanged at **0.61%** (1/165).
- **Same generalization boundary across backbones, larger SFT datasets, RLVR & benchmarks:** 91.94% (57/62), 100.00% (13/13), and 96.55% (28/29) of VBVR-Pro A14B, 5B SFT, and 5B RLVR's out-of-domain passes come from same-rule `Extrapolation`, while **all three score 0.00% on `Composition` and `Cross-Task`**, and convention differences cap `Cross-Benchmark` transfer at 0.68%–4.60%. Comparing `VBVR-Pro 5B SFT` against `VBVR-Pro 5B RLVR` on the exact same 5B backbone isolates RLVR's effect directly: because base video models start near 0% pass@1 (complete reward sparsity), Stage-1 SFT builds competence from scratch as separate task templates, and Stage-2 RLVR lifts In-Domain (19.20% → 30.80%) and same-rule Extrapolation (6.67% → 14.36%) by reinforcing trajectories inside those already-fitted templates while leaving `Composition` (0.00%), `Cross-Task` (0.00%), and `Cross-Benchmark` (0.68% → 0.99%) near zero.

### 3. Why Prior Out-of-Domain Evaluations Looked Optimistic

Prior studies reported higher out-of-domain scores (e.g., `0.532`, or `53.2/100`, for `VBVR-Pro A14B` on `VBVR-Pro OOD`) for two reasons. First, **coarse out-of-domain splits** mix generalization within and beyond familiar task patterns: in `VBVR-Pro Bench`, 78% (39 of 50) of out-of-domain tasks are same-rule `Extrapolation` and 5 are unpaired visual variants, leaving only 4 `Composition` and 2 `Cross-Task` tasks.

Second, VBVR-Pro's official **continuous scorer** (`[0, 1]`, scaled here to `0–100` to match percentage solve rates) is too loose to reflect whether a model actually solves the task. A continuous verifier is sound in principle if its score faithfully tracks valid progress and true correctness; however, VBVR-Pro's official scorer places heavy weight on non-solving signals (such as static background preservation, layout alignment, and non-zero score floors) while using wide pixel tolerances that miss clear errors. Comparing VBVR-Pro's official scorer against actual solve rates from our human-validated `VBVR-Pro Bench` **Strict Verifier** (100% accuracy on 1,000 control videos; **97.48%** blinded human agreement overall and **100.00%**, 59/59, under Reference Length) reproduces published overall continuous means within 0.28–1.24 points across all three VBVR-Pro models, yet shows that unsolved videos still average `51.50` (`VBVR-Pro A14B`), `41.93` (`VBVR-Pro 5B SFT`), `44.26` (`VBVR-Pro 5B RLVR`), and `35.22` (zero-shot `MiniMax-H3`, which earns `37.52/100` overall and `40.81/100` OOD while solving only `5.00%` of tasks). Across the 1,500 Reference Length videos from the three primary post-trained models (`VideoGym-LTX-2.3`, `VBVR-Pro A14B`, and `VBVR-Pro 5B RLVR`), actual solve rates across disjoint score bins stay at **0.0%–4.2%** below 60 and **16.8%** in `[60, 80)`, reach only **42.90%** (142/331) in `[80, 100)`, and stop at **70.43%** (131/186) even at a perfect `100/100`, leaving **29.57%** (55 of 186) of full-score videos unsolved:

<p>
  <img src="docs/assets/figures/fig7_scoring.png" alt="Out-of-domain Venn Triple Intersection counterexample and calibration curve comparing VBVR-Pro's loose official continuous scorer against actual task solve rates" width="100%">
  <sub><b>Figure 7. Why VBVR-Pro's Loose Official Scorer Fails to Reflect Actual Correctness.</b> Evaluation across the 1,500 Reference Length videos from the three primary post-trained models (VideoGym-LTX-2.3, VBVR-Pro A14B, and VBVR-Pro 5B RLVR; 500 VBVR-Pro Bench questions each), comparing VBVR-Pro's official continuous scorer ([0, 1], scaled to 0–100) against actual solve rates from our human-validated VBVR-Pro Strict Verifier (100% accuracy on 1,000 control videos; 97.48% blinded human agreement overall and 59/59 = 100.00% on Reference Length). <b>(a) Loose tolerances and background dilution inflate an unsolved output.</b> On out-of-domain <i>Venn Triple Intersection</i> (color only the central three-circle overlap red), <b>VBVR-Pro 5B RLVR</b> spills red into an adjacent two-circle region yet receives 98.3/100 (85% precision saturation plus whole-canvas preservation gated by a 0.60 floor), whereas our Strict Verifier rejects it (0). <b>(b) Continuous score vs. actual solve rate across disjoint score bins.</b> Plotted at the midpoints of [0, 20), [20, 40), [40, 60), [60, 80), and [80, 100) plus exact 100, actual solve rates stay far below the 1:1 expected line (score = solve rate). The shaded gap shows score inflation (continuous score exceeding actual solve rate): across all 1,187 unsolved videos, failed outputs still average 38.23/100, while actual solve rates reach only 42.90% (142/331) in [80, 100) and 70.43% (131/186) at exact 100, leaving 29.57% (55/186) of full-score videos unsolved.</sub>
</p>

---

## 🗂️ Repository Structure

```text
VideoGym/
├── cli.py                  Unified `videogym` CLI (`data`, `benchmark`, `training`)
├── data/                   246 procedural task generators across 11 task families
├── evaluation/             Seven-level suites, full-video verifiers & VBVR-Pro Bench
│   ├── catalog/            Per-level TOML configs, stratification & task_groups.md
│   ├── in_domain/          In-Domain evaluation catalog (246 tasks)
│   ├── prompt_paraphrase/  Paired Text (246) & Vision (33) Prompt Paraphrase suites
│   ├── extrapolation/      Scale (29) & Mechanism (23) Extrapolation suite
│   ├── composition/        Non-degenerate 2–3-rule Composition suite (34 tasks)
│   ├── cross_task/         Unseen-rule Cross-Task suite (33 tasks)
│   └── cross_benchmark/    VBVR-Pro Bench verifiers, out-of-domain split & scorer comparison
├── inference/              Native LTX-2.3, Wan2.2 / VBVR-Pro, MiniMax-H3 & Diffusers backends
├── training/               Diffusers SFT & Flow-GRPO RLVR pipeline (LTX-2.3 & Wan2.2)
├── docs/                   Static GitHub Pages website (paper & task explorer)
└── tests/                  Generator, verifier, contract & website unit tests
```

<a id="quick-start"></a>

## 🚀 Installation & Quick Start

### 1. Environment Setup & Sanity Check

Create a **Python 3.12+** environment and install `videogym` in editable mode:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e .
videogym benchmark check-catalog
```

Generate three reproducible task instances (add `--video` to encode 16 FPS VP9 `.webm` reference videos; requires **FFmpeg with `libvpx-vp9`** and Pillow with Raqm text layout):

```bash
videogym data generate \
  --tasks angle_bisector \
  --count 3 --seed 42 --num-workers 1 --video \
  --output-root outputs/quickstart
```

### 2. Download or Synthesize Training Data (`VideoGym-Train`)

Download the official 245,884-video [`OpenMOSS-Team/VideoGym-Train`](https://huggingface.co/datasets/OpenMOSS-Team/VideoGym-Train) dataset from Hugging Face (and unpack Parquet shards into the local `families/` tree for `videogym` CLI commands), or synthesize new instances directly:

```bash
# Download official VideoGym-Train and unpack media for CLI training/profiling
hf download OpenMOSS-Team/VideoGym-Train --repo-type dataset --local-dir datasets/videogym-train
python datasets/videogym-train/unpack.py --dataset-dir datasets/videogym-train --workers 16

# Or synthesize multi-family training data from scratch
videogym data generate \
  --task-families geometry spatial_navigation graph_theory \
  --count 1000 --seed 42 --num-workers 16 \
  --video \
  --output-root outputs/videogym-train
```

Omit `--video` to emit prompt, input-image, and ground-truth state records without rendering SFT target videos. All 246 generators are registered in [`data/registry.py`](data/registry.py).

<a id="evaluation"></a>

## ✅ Benchmark Generation & Full-Video Evaluation

### 1. Download, Build, and Score `VideoGym-Test` Packages

Download the frozen 6-level, 3,220-question [`OpenMOSS-Team/VideoGym-Test`](https://huggingface.co/datasets/OpenMOSS-Team/VideoGym-Test) benchmark directly (`hf download OpenMOSS-Team/VideoGym-Test --repo-type dataset --exclude "data/*" --local-dir datasets/videogym-test`), or regenerate packages from a training profile, audit zero training overlap, and run parallel CPU full-video verification (tasks with rendered numeric graph badges use **Tesseract 5** via `brew install tesseract` or `apt-get install tesseract-ocr tesseract-ocr-eng`; override binary path via `TESSERACT_CMD`):

```bash
# 1. Profile training membership and parameter support
videogym benchmark profile \
  --manifest <videogym-train>/canonical_manifest.jsonl --all-training-rows \
  --dataset-name videogym-train --output <training-profile.json>

# 2. Generate 5-question/task In-Domain package (or pass extrapolation/composition/cross_task.toml)
videogym benchmark generate \
  --training-profile <training-profile.json> \
  --config evaluation/catalog/default.toml --tracks id \
  --count-per-task 5 --output-root <in-domain-package>
videogym benchmark audit --dataset <in-domain-package>

# 3. Optional: expand a 5-question-per-task package to 20 questions per task
videogym benchmark generate \
  --training-profile <training-profile.json> \
  --config evaluation/catalog/composition.toml \
  --extend-from <composition-n5-package> --count-per-task 20 \
  --output-root <composition-n20-package>

# 4. Score generated model videos with deterministic full-video verifiers
videogym benchmark score \
  --dataset <benchmark-package> --predictions-root <rollouts-dir> \
  --model videogym-ltx-2.3 --output-root <scores-dir> --workers 16
```

Level-specific preparation and control suites: [Text&nbsp;Prompt&nbsp;Paraphrase](evaluation/prompt_paraphrase/README.md) · [Vision&nbsp;Prompt&nbsp;Paraphrase](evaluation/prompt_paraphrase/vision_prompt_paraphrase/README.md) · [Extrapolation](evaluation/extrapolation/README.md) · [Composition](evaluation/composition/README.md) · [Cross&#8209;Task](evaluation/cross_task/README.md).

### 2. Cross-Benchmark Evaluation (`VBVR-Pro Bench`)

`evaluation/cross_benchmark/vbvr_pro/` provides deterministic full-video verifiers across all 100 VBVR-Pro Bench tasks, the training-relative out-of-domain classification ([`relations.toml`](evaluation/cross_benchmark/vbvr_pro/relations.toml)), and paired continuous-vs-full-video comparison utilities. Benchmark data retains its [upstream license notice](evaluation/cross_benchmark/vbvr_pro/NOTICE.md).

```bash
# Download, prepare public inputs + Reference Length sidecar, and run 1,000 positive/negative controls
videogym benchmark vbvr download --output <vbvr-source>
videogym benchmark vbvr prepare --manifest <vbvr-source>/manifest.jsonl --output-root <vbvr-package>
videogym benchmark vbvr controls --gt-root <vbvr-source> --output <vbvr-controls> --workers 16

# Score candidate rollouts under deterministic full-video verification
videogym benchmark vbvr score \
  --dataset <vbvr-package> --predictions <rollouts-dir> \
  --output <scores-dir> --workers 16

# Optional: run upstream continuous evaluator & pair against full-video verdicts
videogym benchmark vbvr score-continuous \
  --strict <scores-dir>/scores.jsonl --upstream <vbvr-pro-bench-repo> \
  --gt-root <vbvr-source> --output <continuous-scores.json> --workers 16
python -m evaluation.cross_benchmark.vbvr_pro.comparison \
  --pair <model-name> <continuous-scores.json> <scores-dir>/scores.jsonl \
  --output <continuous-comparison.json>
python -m evaluation.cross_benchmark.vbvr_pro.discrimination \
  --pair <model-name> <continuous-scores.json> <scores-dir>/scores.jsonl \
  --output <scorer-discrimination.json>
```

<a id="models"></a>

## 🧠 Inference & Post-Training

<div style="overflow-x: auto;">

| Backbone | Evaluated&nbsp;Models | Rollout&nbsp;Backend (`inference/`) |
| :--- | :--- | :--- |
| **LTX&#8209;2.3&nbsp;(22B)** | `LTX-2.3`&nbsp;(Base), **VideoGym&#8209;LTX&#8209;2.3**&nbsp;(SFT, +&nbsp;Comp&#8209;SFT) | `inference.backends.ltx`&nbsp;(`--base`,&nbsp;`--checkpoint`,&nbsp;`--lora`) |
| **Wan2.2&#8209;I2V&#8209;A14B** | `Wan2.2-I2V-A14B`&nbsp;(Base), `VBVR-Pro A14B`&nbsp;(SFT) | `inference.backends.wan`&nbsp;(`a14b-base`,&nbsp;`a14b`) |
| **Wan2.2&#8209;TI2V&#8209;5B** | `Wan2.2-TI2V-5B`&nbsp;(Base), `VBVR-Pro 5B SFT`&nbsp;(SFT), `VBVR-Pro 5B RLVR`&nbsp;(RLVR) | `inference.backends.wan`&nbsp;(`5b-base`,&nbsp;`5b`,&nbsp;`5b-rlvr`) |
| **MiniMax&#8209;H3&nbsp;(33B)** | `MiniMax-H3`&nbsp;(Base,&nbsp;FL2VA&nbsp;Diffusers) | `inference.backends.minimax_h3` |

</div>

Install optional GPU training/inference dependencies with `pip install -e '.[training]'` (custom Diffusers SFT and Flow-GRPO RLVR adapters across LTX-2.3 and Wan2.2 run via `training/` and `inference.backends.trained_adapter`, while Diffusers LoRA adapters trained on LTX-2.3 can also be merged in-memory during native rollouts via `--lora` in `inference.backends.ltx`). Native LTX-2.3 rollout inference (`inference.backends.ltx`) additionally requires Lightricks' upstream `ltx-core` package installed in the environment.

### 1. Run Rollout Inference (`Reference Length` vs. `Fixed Length`)

Download [`OpenMOSS-Team/VideoGym-LTX-2.3`](https://huggingface.co/OpenMOSS-Team/VideoGym-LTX-2.3) (`hf download OpenMOSS-Team/VideoGym-LTX-2.3 --local-dir models/VideoGym-LTX-2.3`), export or reuse `reference-timing.jsonl` (containing only `id`, `frames`, and `fps`, without any reference pixels or answers) for Reference Length, or pass `--frames 81` for Fixed Length (81f):

```bash
python -m inference.data.timing \
  --dataset <benchmark-package> --output <reference-timing.jsonl>

# Evaluate VideoGym-LTX-2.3 (pass --base for base LTX-2.3, or --lora <adapter-dir> to merge a LoRA adapter)
python -m inference.backends.ltx \
  --inputs <benchmark-package>/model_inputs.jsonl \
  --reference-timing <reference-timing.jsonl> \
  --model-path models/VideoGym-LTX-2.3 \
  --output-root <rollouts-dir> --shards 8 --shard-index 0 --device cuda:0

# Evaluate Wan2.2 / VBVR-Pro models (--model a14b | 5b | 5b-rlvr | a14b-base | 5b-base)
python -m inference.backends.wan \
  --model a14b --inputs <benchmark-package>/model_inputs.jsonl \
  --reference-timing <reference-timing.jsonl> --model-path <wan-or-vbvr-weights> \
  --output-root <rollouts-dir> --shards 8 --shard-index 0 --device cuda:0

# Evaluate open-weights MiniMax-H3 (FL2VA Diffusers workflow conditioned on Qwen3-VL-32B)
python -m inference.backends.minimax_h3 \
  --inputs <benchmark-package>/model_inputs.jsonl \
  --reference-timing <reference-timing.jsonl> --model-path <minimax-h3-weights> \
  --output-root <rollouts-dir> --shards 8 --shard-index 0 --device cuda:0
```

### 2. Custom Post-Training with Diffusers SFT & Flow-GRPO RLVR

**VideoGym-LTX-2.3** in our paper is trained via native full-DiT SFT on `VideoGym-Train` from `ltx-2.3-22b-dev` across 28 `8k+1` frame buckets (25–241 frames) at 768×512 (24 FPS, freezing the Gemma 3 text encoder, text connectors, and Video VAE; AdamW with linear LR `1e-5` → `1e-6`, audio loss disabled, 10 epochs on 32 H200 GPUs), alongside compositional continual SFT (`+ Comp-SFT`, 3 additional epochs on 8,800 multi-rule videos across 11 Composition tasks mixed `1:2` with 17,600 `VideoGym-Train` replay videos). Because matched base video models score 0.00% pass@1 across `VideoGym-Test` (complete reward sparsity for RLVR from base) and online video rollouts across 246 tasks on a 22B backbone are computationally prohibitive, our paper evaluates two-stage SFT + RLVR against its matched Stage-1 SFT checkpoint via `VBVR-Pro 5B SFT` and `VBVR-Pro 5B RLVR` (DanceGRPO + CPS). For custom post-training experiments across LTX-2.3 and Wan2.2, `training/` provides a unified Diffusers-based SFT and Flow-GRPO RLVR pipeline (full-parameter or LoRA with DDP/FSDP, dynamic temporal frame bucketing, modality isolation, and Flow-CPS / Flow-SDE group rollouts), paired with `python -m inference.backends.trained_adapter` (or `python -m inference.backends.ltx --lora`):

```bash
videogym training export-data \
  --manifest <canonical_manifest.jsonl> --output <train.jsonl> --samples-per-task 1000

videogym training launch \
  --config training/configuration/presets/wan_ti2v.toml \
  --manifest <train.jsonl> --output-dir <sft-run> \
  --tuning full --sharding fsdp --processes 8

videogym training launch \
  --config training/configuration/presets/wan_ti2v.toml \
  --manifest <train.jsonl> --output-dir <rl-run> \
  --stage flow_grpo --warm-start <sft-run>/adapter \
  --tuning full --sharding fsdp --processes 8
```

Presets are located in [`training/configuration/presets/`](training/configuration/presets/).

<a id="project-page"></a>

## 🌐 Project Website

[`docs/`](docs/) powers the live [**VideoGym Project Website**](https://videogym.github.io/VideoGym/), presenting the paper overview, synchronized multi-model rollout comparisons (30 cases, 118 videos) across all empirical findings, and an integrated **Task Explorer** covering all seven generalization levels (744 evaluation task entries, <i>I</i><sub>0</sub> inputs, exact prompts <i>P</i>, and H.264 reference videos).

```bash
# Preview the static website locally at http://127.0.0.1:8000
python3 -m http.server -d docs 8000
```

<a id="development"></a>

## 🧪 Development & Verification

Run static checks, catalog verification, and the full regression suite from the repository root:

```bash
pip install -e '.[dev]'
videogym benchmark check-catalog
python -m pytest -q
node --test tests/website/test_metrics.cjs
```

<a id="citation"></a>

## 📝 Citation

If you find **VideoGym** useful in your research, please consider starring this repository and citing our paper:

```bibtex
@article{chen2026videogym,
  title={Can Video Generation Models Really Learn to Reason?},
  author={Chen, Hongji and Tong, Jingqi and Li, Hangcheng and Li, Mingzhe and Mou, Yurong and Yang, Yongzhuo and Zhang, Haowei and Wang, Zile and Xie, Zhide and Qiu, Shenling and Chen, Ke and Hu, Xiaomeng and Li, Chenglin and Dou, Shihan and Deng, Hokin and Zheng, Yining and Ho, Tsung-Yi and Zhao, Jun and Chen, Xinchi},
  journal={arXiv preprint arXiv:2612.19990},
  year={2026}
}
```

## 📄 License

Original code in this repository is released under the [Apache-2.0 License](LICENSE). Bundled fonts and adapted VBVR-Pro Bench materials retain their respective upstream terms ([`NOTICE.md`](evaluation/cross_benchmark/vbvr_pro/NOTICE.md)).
