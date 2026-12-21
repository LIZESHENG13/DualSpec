# -*- coding: utf-8 -*-
"""SCAE_SASRec: Dual-Spectrum Sequential Semantic-Collaborative Autoencoder on SASRec."""
import torch
from torch import nn

from recbole.model.abstract_recommender import SequentialRecommender
from recbole.model.layers import TransformerEncoder
from recbole.model.sequential_recommender.scae_core import SCAEMixin


class SCAE_SASRec(SCAEMixin, SequentialRecommender):
    def __init__(self, config, dataset):
        super(SCAE_SASRec, self).__init__(config, dataset)
        self.n_layers = config["n_layers"]
        self.n_heads = config["n_heads"]
        self.hidden_size = config["hidden_size"]
        self.inner_size = config["inner_size"]
        self.hidden_dropout_prob = config["hidden_dropout_prob"]
        self.attn_dropout_prob = config["attn_dropout_prob"]
        self.hidden_act = config["hidden_act"]
        self.layer_norm_eps = config["layer_norm_eps"]
        self.initializer_range = config["initializer_range"]

        self.position_embedding = nn.Embedding(self.max_seq_length, self.hidden_size)
        self.trm_encoder = TransformerEncoder(
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            hidden_size=self.hidden_size,
            inner_size=self.inner_size,
            hidden_dropout_prob=self.hidden_dropout_prob,
            attn_dropout_prob=self.attn_dropout_prob,
            hidden_act=self.hidden_act,
            layer_norm_eps=self.layer_norm_eps,
        )
        self.LayerNorm = nn.LayerNorm(self.hidden_size, eps=self.layer_norm_eps)
        self.dropout = nn.Dropout(self.hidden_dropout_prob)

        # Initialize backbone first, then attach SCAE core (keeps anchor / 0-init gate untouched!)
        self.apply(self._init_weights)
        self._init_scae_core(config, dataset, emb_dim=self.hidden_size, extra_tokens=0)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=self.initializer_range)
            if module.bias is not None:
                module.bias.data.zero_()
        elif module is self.position_embedding:
            module.weight.data.normal_(mean=0.0, std=self.initializer_range)
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def _encode_user_state(self, item_seq, item_seq_len):
        L = item_seq.size(1)
        all_emb = self.get_all_emb()
        pos_ids = self.pos_ids_base[:, :L].expand_as(item_seq)
        input_emb = all_emb[item_seq] + self.position_embedding(pos_ids)
        input_emb = self.dropout(self.LayerNorm(input_emb))
        extended_attention_mask = self.get_attention_mask(item_seq)
        trm_output = self.trm_encoder(input_emb, extended_attention_mask, output_all_encoded_layers=True)
        return self.gather_indexes(trm_output[-1], item_seq_len - 1)

    def calculate_loss(self, interaction):
        return self._scae_next_item_loss(interaction)

    def predict(self, interaction):
        scores = self._scae_full_sort_predict(interaction)
        test_item = interaction[self.ITEM_ID]
        return scores[torch.arange(scores.size(0), device=scores.device), test_item]

    def full_sort_predict(self, interaction):
        return self._scae_full_sort_predict(interaction)
