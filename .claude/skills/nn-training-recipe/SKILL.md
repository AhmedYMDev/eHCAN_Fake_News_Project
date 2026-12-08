---
name: nn-training-recipe
description: Step-by-step process for training a neural network on a new problem, based on Andrej Karpathy's "A Recipe for Training Neural Networks" (2019). Use when starting, debugging or reviewing a model training project, when results look suspiciously good or bad, when choosing baselines, or when the user asks "how should I train / debug / improve this model". Covers data inspection, baselines and sanity checks, overfitting, regularization, tuning and final gains.
---

# Neural network training recipe

Source: Andrej Karpathy, *A Recipe for Training Neural Networks*, 2019 —
https://karpathy.github.io/2019/04/25/recipe/. This skill paraphrases the post; read it for the full text.

## Two facts behind the recipe

1. **Training is a leaky abstraction.** Libraries make it look plug-and-play, but they do not make a network work for you. Using them without understanding them usually fails.
2. **Training fails silently.** A misconfigured pipeline rarely raises an error; it trains and quietly works worse (labels not flipped with augmented images, target leaking into the input, clipping the loss instead of the gradients...).

So: no "fast and furious" approach. Be thorough, defensive, paranoid, and visualize everything. Go **from simple to complex**, make a **concrete hypothesis before each step**, then confirm it with an experiment. Never add a lot of unverified complexity at once.

## How to apply this skill

Work through the stages in order. At each stage, state the hypothesis, run the check, and report what was found before moving on. If a check fails, stop and find the bug: do not continue to the next stage.

## 1. Become one with the data

Do not touch model code yet.

- Spend hours reading **thousands of examples**. Look for duplicates, corrupted examples or labels, class imbalance, and biases.
- Watch how *you* classify the examples: does it need local features or global context? Which variation is spurious and could be removed in preprocessing? How noisy are the labels?
- The trained network is a compressed version of the dataset: if a prediction is inconsistent with what you saw in the data, something is off.
- Write small scripts to search, filter and sort by anything (label, length, source...), and plot distributions and **outliers**. Outliers almost always expose data or preprocessing bugs.

## 2. End-to-end skeleton + dumb baselines

Build the full train + evaluation pipeline with a model you cannot get wrong (linear classifier, tiny net), and earn trust in it.

- **Fix the random seed** so two runs give the same result.
- **Simplify**: turn off augmentation and every other extra.
- **Evaluate on the whole test set**, not smoothed batch losses.
- **Verify the loss at init** (e.g. `-log(1/n_classes)` for softmax).
- **Init well**: set the final bias to the data mean or class prior (e.g. 1:10 imbalance → predict 0.1 at init). Avoids "hockey stick" loss curves.
- **Human baseline**: track interpretable metrics (accuracy) and compare with human accuracy where possible.
- **Input-independent baseline**: train with inputs set to zero. The real model must do better, otherwise it is not using the input.
- **Overfit one batch** of a few examples to ~zero loss, with labels and predictions plotted together. If it cannot, there is a bug.
- **Verify the training loss decreases** when you add a little capacity.
- **Visualize just before the net**: decode the exact tensors and labels going into `model(x)`. This is the only source of truth.
- **Visualize prediction dynamics** on a fixed batch over training. Jitter reveals learning-rate or stability problems.
- **Use backprop to chart dependencies**: make the loss depend only on example *i* and check that only input *i* gets a non-zero gradient (catches mixing across the batch, or a model seeing the future).
- **Generalize a special case**: write the specific, loop version first, get it right, then generalize or vectorize and check the result is identical.

## 3. Overfit

Goal: a model big enough to reach low *training* loss. If no model can, suspect a bug.

- **Don't be a hero**: copy the simplest well-performing architecture from the most related paper.
- **Adam with lr 3e-4** is a forgiving starting point.
- **Add complexity one piece at a time** (one input signal or feature at a time) and confirm each brings the expected gain.
- **Don't trust learning-rate decay defaults** copied from other projects; prefer a constant LR first and tune decay at the very end.

## 4. Regularize

Trade some training accuracy for validation accuracy.

- **Get more real data**: by far the best regularizer.
- **Data augmentation**, then **more creative augmentation** (synthetic or simulated data).
- **Pretrain** / use pretrained networks whenever possible.
- **Smaller input dimensionality**: remove features that may carry **spurious signal**.
- **Smaller model** using domain knowledge; **smaller batch size**; **dropout** (carefully with batch norm); **weight decay**; **early stopping** on validation loss.
- **Try a larger model** with early stopping: it can beat a smaller one.
- Check first-layer weights and activations: noise or odd artifacts hint at problems.

## 5. Tune

- **Random search over grid search**: some hyperparameters matter much more than others.
- Bayesian optimization tools exist; a wide, patient exploration is what counts.

## 6. Squeeze out the juice

- **Ensembles** give a near-guaranteed gain of about 2%; distill them if inference cost matters.
- **Leave it training**: networks keep improving longer than you expect after the validation loss seems flat.

## Checklist for text classification projects (e.g. fake news detection)

These follow from stage 1 and 2 applied to labelled text:

- [ ] Read examples of each class side by side. Any boilerplate, source signature or formatting that differs by class?
- [ ] Check how labels were assigned (per article, or per source/site?). Source-level labels invite shortcut learning.
- [ ] Train a TF-IDF + logistic regression baseline and print its top-weighted words per class. Words naming a source or its formatting mean the label leaks through the text.
- [ ] If a simple baseline is already very high, treat it as a warning, not a success.
- [ ] Split train/val/test by group (source, author, time), not at random, and remove near-duplicates across splits.
- [ ] Inspect the most attended or most influential tokens of the trained model for spurious cues.
- [ ] Evaluate on an external dataset before claiming the model generalizes.
