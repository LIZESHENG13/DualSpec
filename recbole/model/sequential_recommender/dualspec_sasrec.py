# -*- coding: utf-8 -*-
"""DualSpec_SASRec: Joint Spectral Inversion and Distillation on SASRec."""
from recbole.model.sequential_recommender.scae_sasrec import SCAE_SASRec


class DualSpec_SASRec(SCAE_SASRec):
    """Paper-named alias for DualSpec on the SASRec backbone.

    Set ``--dual_alpha=0.0`` for standalone DualSpec-Lite (zero serving neighbor table)
    and ``--dual_alpha=0.18`` (Amazon) / ``0.04`` (Yelp) for full DualSpec.
    """
    pass
