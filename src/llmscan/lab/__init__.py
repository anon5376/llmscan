"""Neuron Lab: look inside a model while it runs, intervene, and test what the interventions show.

Operations (`llmscan ops` lists them with parameters):

    lab.devices / lab.model         what can run, and how a model is addressed
    lab.trace                       per-layer, per-token activations, layer predictions, top neurons
    lab.attention                   attention maps and head statistics
    lab.neuron                      one neuron across prompts
    lab.compare_prompts             two prompts, layer by layer
    lab.features                    PCA of a layer over a prompt set
    lab.intervene                   same questions before / after a temporary intervention
    lab.compare_models              same questions to an original and a modified model
    lab.find_neurons                neurons correlated with a behaviour, then tested causally
    lab.causal                      effect of ablating neurons or heads vs random controls
    lab.patch                       activation patching between a clean and a corrupted prompt
    lab.bake                        write interventions into a copy of the weights, where exact
    lab.experiment / lab.replay     save a run to a file and reproduce it
    steer.extract / compose / interpolate / apply / bake

Vocabulary used in every result: a *correlation* is something observed in activations; an
*effect* comes from an intervention and is reported next to a control. Results never name what a
neuron "means".

Only `llmscan.runtime` imports torch; this package is numpy plus calls into the runtime.
"""

from llmscan.lab import experiment, intervene, observe, steer  # noqa: F401  (registers the operations)
