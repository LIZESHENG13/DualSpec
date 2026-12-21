# -*- coding: utf-8 -*-
"""SCAE_GRU4Rec: Dual-Spectrum Sequential Semantic-Collaborative Autoencoder on GRU4Rec."""
import torch
from torch import nn
from torch.nn.init import xavier_uniform_

from recbole.model.abstract_recommender import SequentialRecommender
from recbole.model.sequential_recommender.scae_core import SCAEMixin


class SCAE_GRU4Rec(SCAEMixin, SequentialRecommender):
    def __init__(self, config, dataset):
        super(SCAE_GRU4Rec, self).__init__(config, dataset)
        self.embedding_size = config["hidden_size"]
        self.hidden_size = config["hidden_size"]
        self.num_layers = config["num_layers"]
        self.dropout_prob = config["dropout_prob"]

        self.emb_dropout = nn.Dropout(self.dropout_prob)
        self.gru_layers = nn.GRU(
            input_size=self.embedding_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            bias=False,
            batch_first=True,
        )
        self.dense = nn.Linear(self.hidden_size, self.embedding_size)

        self.apply(self._init_weights)
        self._init_scae_core(config, dataset, emb_dim=self.embedding_size, extra_tokens=0)

    def _init_weights(self, module):
        if isinstance(module, nn.GRU):
            xavier_uniform_(module.weight_hh_l0)
            xavier_uniform_(module.weight_ih_l0)

    def _encode_user_state(self, item_seq, item_seq_len):
        all_emb = self.get_all_emb()
        item_seq_emb = self.emb_dropout(all_emb[item_seq])
        gru_output, _ = self.gru_layers(item_seq_emb)
        gru_output = self.dense(gru_output)
        return self.gather_indexes(gru_output, item_seq_len - 1)

    def calculate_loss(self, interaction):
        return self._scae_next_item_loss(interaction)

    def predict(self, interaction):
        scores = self._scae_full_sort_predict(interaction)
        test_item = interaction[self.ITEM_ID]
        return scores[torch.arange(scores.size(0), device=scores.device), test_item]

    def full_sort_predict(self, interaction):
        return self._scae_full_sort_predict(interaction)
