## Background

A predictive model is useful only if it works on data it has not seen. Cross-validation is the usual way to
estimate that: the samples are divided into parts, the model is built without one part and judged on it, and the
procedure is repeated until every sample has been judged once. The estimate is honest only if everything the
prediction depends on was built without the sample being predicted.

Most analyses of biological data do not go straight from measurements to a model. Values are put on a common
scale, missing entries are filled in, differences between batches or sites are removed, features that vary little
are dropped, and the many thousands of measured quantities are reduced to a manageable number, either by keeping
the features that differ most between the groups or by replacing them with a few components, factors or embeddings.
These steps are not neutral descriptions of the data: each one is fitted, and what it learns depends on which
samples it was given. When they are carried out once on the whole dataset and the cross-validation is wrapped
around the modelling step alone, every held-out sample has already contributed to the features, the scale and the
coordinate system in which it is later predicted.

That this inflates the estimate has been known in genomics for more than twenty years, since Ambroise and McLachlan
showed that selecting genes on all samples before cross-validation made a classifier of noise look almost perfect,
and it has been rediscovered in neuroimaging as circular analysis, in model selection as the bias of choosing
hyperparameters on the same folds that report the result, and recently in a survey of leakage across many fields
of applied machine learning. What is not known is how much it matters for the literature as it stands: how far the
numbers that readers see move when the same analysis is rerun with its fitted steps confined to the training
samples, which steps are responsible, and whether the comparisons that papers draw their conclusions from — this
method beats that one, these features are biomarkers, this signature predicts survival — survive the correction.
The answer cannot be read off a simulation, because it depends on how much real signal each dataset carries, and it
cannot be read off a single reanalysis, because the effect ranges from nothing to everything.

Here we rebuild published benchmarks from their own data and ask what changes. [Counts and headline results follow
once the audit is complete.]
