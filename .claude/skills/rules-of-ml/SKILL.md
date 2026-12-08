---
name: rules-of-ml
description: Google's "Rules of Machine Learning: Best Practices for ML Engineering" (Martin Zinkevich), 43 rules for building and shipping ML systems. Use when planning an ML project or product feature, setting up a first pipeline, choosing objectives and metrics, engineering features, comparing or launching models, checking training/serving skew, deploying a model behind an app, or deciding what to do when performance plateaus. Complements nn-training-recipe, which covers training a single neural network.
---

# Rules of Machine Learning

Source: Martin Zinkevich, *Rules of Machine Learning: Best Practices for ML Engineering*, Google —
https://developers.google.com/machine-learning/guides/rules-of-ml. This skill paraphrases the guide; read it for the full text and examples.

## Core idea

> Do machine learning like the great engineer you are, not like the great machine learning expert you aren't.

Most problems are engineering problems, and most gains come from good features, not clever algorithms. The basic approach:

1. Make the pipeline solid end to end.
2. Start with a reasonable objective.
3. Add common-sense features in a simple way.
4. Keep the pipeline solid.

Only move to complex ML once the simple tricks stop paying off: complexity slows every later release.

## How to apply this skill

Identify which phase the project is in (before ML, first pipeline, feature engineering, plateau), apply the rules of that phase, and point out which rules the project currently breaks, with a concrete fix for each.

## Before machine learning

1. **Don't be afraid to launch without ML.** A simple heuristic may get you most of the way; use ML when you have data.
2. **Design and implement metrics first.** Log and measure before building the model; it also shows what is changing and what matters.
3. **Choose ML over a complex heuristic.** A complex heuristic is unmaintainable; an ML model is easier to update.

## Phase I: your first pipeline

4. **Keep the first model simple and get the infrastructure right.** The first model brings the biggest gain; make sure data reaches it, evaluation is right, and serving works.
5. **Test the infrastructure independently from the ML.** Check the data going in and the model coming out on their own.
6. **Be careful about dropped data when copying pipelines.** A reused pipeline may silently filter out the data you need.
7. **Turn heuristics into features, or handle them externally.** Don't throw away existing domain knowledge.

**Monitoring**

8. **Know your freshness requirements**: how fast does performance degrade with an old model?
9. **Detect problems before exporting models**: sanity-check on held-out data before serving.
10. **Watch for silent failures**: stale tables or missing features degrade quality without errors.
11. **Give feature columns owners and documentation.**

**Your first objective**

12. **Don't overthink which objective you optimize** at first: many metrics move together early on.
13. **Pick a simple, observable and attributable metric** for the first objective.
14. **Start with an interpretable model**: it makes debugging much easier (e.g. linear or logistic models whose predictions read as probabilities).
15. **Separate spam filtering from quality ranking** in a policy layer.

## Phase II: feature engineering

16. **Plan to launch and iterate.** This won't be the last model; keep features, code and pipeline easy to change.
17. **Start with directly observed features** rather than learned ones.
18. **Explore features of content that generalize across contexts.**
19. **Use very specific features when you can**, given enough data.
20. **Combine and modify features in human-understandable ways** (discretize, cross).
21. **The number of feature weights you can learn is roughly proportional to the amount of data.**
22. **Clean up features you no longer use.**

**Human analysis of the system**

23. **You are not a typical end user.** Don't judge quality only from your own impression; use metrics and real users.
24. **Measure the delta between models**: how much do predictions change between the old and new model?
25. **Utilitarian performance trumps predictive power**: what matters is the decision the model drives.
26. **Look for patterns in the measured errors, and create new features** from them.
27. **Quantify observed undesirable behavior** before trying to fix it.
28. **Identical short-term behavior does not mean identical long-term behavior.**

**Training-serving skew** (training performance differs from serving performance)

29. **Log the features used at serving time and train on them.** This is the best way to train like you serve.
30. **Importance-weight sampled data; don't drop it arbitrarily.**
31. **Data from joined tables may change** between training and serving.
32. **Re-use code between the training and serving pipelines.**
33. **Train on data up to a date, test on data after it.** A time-based split reflects real performance better.
34. **For binary filtering, accept small short-term losses for very clean data.**
35. **Beware of the inherent skew in ranking problems.**
36. **Avoid feedback loops with positional features.**
37. **Measure training/serving skew**: training vs held-out vs next-day vs live performance.

## Phase III: slowed growth, refinement and complex models

38. **Don't waste time on new features if unaligned objectives are the issue.**
39. **Launch decisions are a proxy for long-term product goals.**
40. **Keep ensembles simple.**
41. **When performance plateaus, look for qualitatively new sources of information** rather than refining existing signals.
42. **Diversity, personalization and relevance are less correlated with popularity than you think.**
43. **Your friends tend to be the same across products; your interests tend not to be.**

## Checklist for a student ML project with a web app

Derived from the rules above:

- [ ] A simple, interpretable baseline (rule 14) exists and its errors were read (rule 26).
- [ ] Infrastructure was tested apart from the model (rule 5): data in, predictions out.
- [ ] Training and the app's `predict` share the same preprocessing code (rule 32).
- [ ] The test split reflects real use: later data or unseen sources (rule 33).
- [ ] Performance is reported on training, held-out and new external data, and the gaps are explained (rule 37).
- [ ] The metric matches the real goal (rules 2, 13, 39).
- [ ] At a plateau, new data sources were considered before more tuning (rule 41).
