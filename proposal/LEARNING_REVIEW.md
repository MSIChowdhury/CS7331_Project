# Learning contribution: focused review and design correction

Reviewed 2026-09-23. Proposal-stage documentation only: no learner implemented,
no new experiments, no Phase A start. This is a bounded search, not a systematic
review or proof that the exact combination has never appeared before.

## Claim and scope decision

**Hypothesis:** a kernel-generalized controller conditioned on bottleneck state
reduces the hindsight-reference gap compared with rule-based and discrete-table
Q-learning under matched accuracy constraints, and transfers to unseen LiDAR
detector/dataset configurations without retraining.

The contribution proposed is the control formulation plus evaluation under
exogenous backbone precision. Q-learning, kernel interpolation, and adaptive
inference are not inventions of BMQ. No new learning algorithm or convergence
theorem is claimed. The hypothesis can fail, including because downstream
actions cannot address preprocessing or because myopic decisions suffice.

Scope check: bootstrapped targets and matched baseline/reference semantics repair
the already-committed Q-learning design. Gamma=0 is a narrow diagnostic of whether
future credit matters, within the existing sensitivity evaluation, not a new
controller family. No deep RL, learned encoder, detector, action family,
pipeline/dataset configuration, or figure is added. The sequential restriction
must be disclosed; we will not add artificial switching costs to justify RL.

## Primary-source findings

| Work and source | Established contribution | Consequence for BMQ |
|---|---|---|
| [Watkins & Dayan, Q-learning, 1992](https://www.gatsby.ucl.ac.uk/~dayan/papers/cjch.pdf) | TD action-value updates include discounted next-state value; the theorem has discrete-representation and sampling assumptions. | Correct the omitted bootstrap; do not claim that theorem applies to our bounded kernel estimator. |
| [Ormoneit & Sen, Kernel-Based Reinforcement Learning, 2002](https://link.springer.com/article/10.1023/A:1017928328829) | Kernel-based RL and an approximate Bellman formulation are established. | Neither kernel generalization nor non-neural RL is novel. Our online kernel TD design is not a reproduction of their full algorithm. |
| [HAQ, Wang et al., CVPR 2019](https://arxiv.org/abs/1811.08886) | Hardware feedback guides RL-based mixed-precision selection. | Precision selection is excluded from our action space; precision is an experimental input. |
| [Chameleon, Jiang et al., SIGCOMM 2018](https://www.microsoft.com/en-us/research/?p=486414) | Adapts video-analytics configurations to trade resources against accuracy, exploiting workload correlations. | Broad claims that adaptive perception configuration is new are unjustified. |
| [IPA, Ghafouri et al., JSys 2024](https://arxiv.org/abs/2308.12871) | Integer programming adapts model variants, batching, and replication under latency objectives. | Pipeline adaptation is established; BMQ studies single-GPU downstream settings under fixed precision. |
| [ReSPEC, Liu et al., 2026 preprint](https://arxiv.org/abs/2602.10547) | RL adjusts multispectral sensor acquisition settings on a rover. | Robotics resource-aware RL already exists. BMQ changes software postprocessing, not physical sensing. |
| [Learned NMS for 3D Object Detection, Osterburg et al., IV 2026](https://arxiv.org/abs/2606.03568) | Learned detection filtering replaces heuristic NMS using neural modules. | Learned LiDAR postprocessing is not new. BMQ keeps NMS algorithms and adjusts placement/score filtering without a neural policy. |

Source depth: Q-learning update/theorem checked in the original paper;
kernel-RL publication metadata/abstract checked at the publisher; adjacent
systems checked in author/publisher abstracts and Chameleon's author-hosted
publication description. These support the distinctions above, not exhaustive
claims about every experiment or implementation in those papers. No absence
claim is inferred from an abstract.

Search families: kernel RL/Bellman Q-learning; runtime inference-pipeline
adaptation; robotics sensor reconfiguration; LiDAR learned/adaptive NMS and
quantization bottlenecks. Search results were screened for primary sources.
Broader QuantPipe/QPART and other named references in older project notes are
not treated as verified by this check and are not added to the proposal.

## Formulation resolutions

- **Representation:** a discrete Q-table baseline versus kernel-based,
  nonparametric Q-value approximation. Existing TQL labels remain, but the
  mathematical distinction is stated explicitly.
- **Transitions:** one-knob actions preserve the other setting; real switching
  costs count. This provides action-dependent state, but does not establish a
  useful long-horizon advantage. Compare gamma=0 and discounted learning.
- **State availability:** use completed-frame timing and already-computed current
  workload features. Never use future timing, labels, or fake sequence ordering.
- **Targets:** retain transitions and TD-updated values, not only rewards.
  Match discount, reward, data, masks, and exploration across both learners.
- **Accuracy:** offline training-only native-metric lookup supplies an estimated
  quality penalty; held-out AP is evaluation-only. Report proxy error/failures;
  a safety filter is not a guarantee. Accuracy violations are group-level.
- **Transfer:** freeze memory, preprocessing/scaling, safety lookup, and policy;
  disable target updates and exploration for the zero-shot condition.
- **Reference:** a model-based hindsight sequence reference obeys the same
  one-knob transitions. A per-frame greedy best action is not that oracle.
- **Claims:** measure overhead and estimate stability; do not presume
  sub-millisecond decisions, convergence, zero violations, or generalization.

Full operational specification: [METHODOLOGY.md](../METHODOLOGY.md),
"Tabular Q-Learning Autotuner." Proposal language should prominently describe
the controller as an intended contribution while distinguishing established
algorithmic ingredients from the empirical claim we will test.
