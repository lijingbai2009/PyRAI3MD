"""
Default hyperparameters per model type, kept free of TensorFlow.

The container's selection module imports the model classes, so importing
it from the skill's query interface would pull the whole neural-network
stack into discovery. The dictionaries themselves carry no imports; this
module is the light entry point both sides share.
"""

import copy

from .hyper_mlp_e import DEFAULT_HYPER_PARAM_ENERGY
from .hyper_mlp_eg import DEFAULT_HYPER_PARAM_ENERGY_GRADS
from .hyper_mlp_g2 import DEFAULT_HYPER_PARAM_GRADS2
from .hyper_mlp_nac import DEFAULT_HYPER_PARAM_NAC

_DEFAULTS = {
    'mlp_eg': DEFAULT_HYPER_PARAM_ENERGY_GRADS,
    'mlp_e': DEFAULT_HYPER_PARAM_ENERGY,
    'mlp_g2': DEFAULT_HYPER_PARAM_GRADS2,
    'mlp_nac': DEFAULT_HYPER_PARAM_NAC,
    'mlp_nac2': DEFAULT_HYPER_PARAM_NAC,
}


def default_hyperparameters(model_type):
    """Return a deep copy of one model type's default hyperparameters."""
    try:
        return copy.deepcopy(_DEFAULTS[model_type])
    except KeyError:
        raise KeyError(
            "unknown model type %r; expected one of %s"
            % (model_type, ', '.join(sorted(_DEFAULTS))))