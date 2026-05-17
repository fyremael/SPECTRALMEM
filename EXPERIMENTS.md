# Experiment Plan

## Experiment 1: Synthetic key-value memory write

Train a tiny frozen-base classifier on retain data. Insert a low-rank memory adapter and write new cue-target associations.

Compare:

1. ordinary adapter;
2. adapter + orthogonality regularization;
3. adapter + orthogonality + spectral gap regularization;
4. adapter + gap + cross-subspace isolation.

Expected result: spectral regularization improves robustness and locality without severely damaging retain accuracy.

## Experiment 2: Cue perturbation robustness

Evaluate memory recall under Gaussian noise, token substitutions, or paraphrases.

Hypothesis:

\[
\gamma_m \uparrow \Rightarrow \text{perturbed recall} \uparrow.
\]

## Experiment 3: Continual-learning interference

After writing memories \(A\), train on unrelated memories \(B\). Track:

- recall of \(A\);
- \(\gamma_A(t)\);
- subspace drift of \(U_A(t)\);
- overlap \(\|U_A^\top U_B\|\).

Hypothesis: larger initial gap predicts slower memory decay.

## Experiment 4: Targeted forgetting

Compute memory subspace \(U_m\). Apply activation damping:

\[
h \mapsto h - \alpha U_mU_m^\top h.
\]

Measure selective drop in memory recall versus retain accuracy.

Hypothesis: cleaner gapped memory subspaces are more controllably forgettable.

## Experiment 5: Relearning work

After forgetting, fine-tune until memory recall recovers. Measure update energy:

\[
W=\sum_t\|\Delta\theta_t\|^2.
\]

Hypothesis: true gap collapse increases relearning work; output suppression without gap collapse does not.

