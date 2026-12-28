---
title: Epiplexity, Soft Priors, and Compression
date: 2026-11-26
is_post: true
---

## Machine Learning as Compression

The thing that has been striking to me lately has been this reframing of DNNs as
compressors. This was explored in a few videos of 3blue1brown, but overall the
idea is that prediction and compression go hand in hand. If you have a model
that needs to predict some quantity and give it a large dataset + training
recipe, then we will basically optimize a function that compreses the dataset
into a set of patterns that are predictive of the labels. 

I love the idea of DNNs as a set of functions optimized for a particular task
(or a spectrum of tasks). So we have this recipe to take a bunch of data
generate a model. Over the years the machine learning practicioner community has
develop several "recipes" that seem to work across different domains and model
types. 

Rather than thinking of these as one off success stories, I have been trying to
find out what our current "theories of deep learning" are. What sort of theory
gives us reasonably prescriptive actions to take or things to acknowledge when
met with a deep learning task.

## Inductive Priors and Model Capacity

AGW has done some extensive research in this space and has a nice set of tools
for reasoning about what is going on here. Terms like soft inductive biases,
hypothesis spaces, generalization etc. What does all of this mean and how does
it let me train better models? I'm not sure but let's try to reason through some
of this content together.

A great example that he uses for intuition is polynomial regression. Say you
have some regression you are learning, like fitting some noisy points that look
roughly like a line. Would you use a linear fit, cubic fit, or a 10k polynomial fit?
AGW makes the argument that you want to use the 10k polynomial when you can as
, given a good corresponding prior, it can learn to to fit that data and much
more. In this example if you apply a order-dependent regularizer (cost scales
with each additional polynomial term used), then the model can still learn a
roughly linear function outside of the training data, but still fit the noise.
It's also a much more flexible model as it can fit much more complicated
relationships than the simple noisy linear one. 

Our beliefs about the complexity of the data generating process are independent
of the number of samples we receive, so why would amount of data affect our
model capacity? We should allow our computation bounds to dictate the functions
we can learn before we consider the data.

This example gets to the heart of what he means about soft inductive priors +
large hypothesis spaces. Use the highest capacity model you can reasonably get
away with, and then apply priors that the model can optimize against vs a hard
restriction. More concretely, he would argue that instead of training a CNN
(which bakes in translational equivariance) one should train a more flexible
model with a prior that biases the network towards equivariance but allows it to
still learn non-equivariant data if there are violations. 

This gives a bit of explanatory power to why we have seen Transformer-based
models take over an incredible number of domains. They very little structure
enforced (permuation invariance, which can be fixed w/ position encoding,
content-based pairwise routing) and so they can learn an incredibly large
function class compared to MLPs/CNNs/RNNs. He has less to say about the soft
priors for transformers other than that deep models seem to have a particular
bias towards low complexity solutions. I would also love to know if there is any
equivalent of an "order-dependent" prior for deep models. So a vision transformer can do everything
a CNN can do, but is able to fit particular patterns in data that violate the
CNNs hard priors.

## Explanations for other phenomena

### Benign Overfitting

A typical fear that plagues many ML practioners is that of model overfitting.
This is actually a pretty tricky to pin down, but generally means that your
model is getting a perfect score on the train set but is performing poorly on
held out data. *Benign* overfitting refers to the capability of a model to
simultaneously learn a good model of the data, while still fitting noise in the
data. A demonstration of this was a paper that showed if you train an ImageNet
model on data with the labels randomly shuffled, it would perform perfectly on
the training data. Then with the exact same recipe (regularization etc that was
supposed to prevent overfitting), you can train tha model to learn generalizable
features on the same dataset with correct labels. This isn't anything
mysterious under out model capacity description. The model has the capacity to
perfectly memorize the dataset if needed, but has (implicit) priors to learn simpler
solutions if they can be found from the training data.

### Overparameterization

Why do much larger models seem to generalize better than smaller ones? Even on
the same amount of data? This is well understood from what I can tell, but a
rough sketch of an argument seems to be that "flat" solutions in high
dimensional spaces get exponentially larger in volume compared to small local
minima. So its seems that even if the model doesn't need all the parameters,
having them makes it much more likely to land in a good, generalizable solution. 

I would love to explore more about this, and if there is anything we can do to
get the same "small" models directly without having to go through the large
models.

### Double Descent



## Epiplexity


