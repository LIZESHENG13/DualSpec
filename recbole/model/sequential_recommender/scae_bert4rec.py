# -*- coding: utf-8 -*-
"""SCAE_BERT4Rec: Dual-Spectrum Sequential Semantic-Collaborative Autoencoder on BERT4Rec."""
import torch
from torch import nn
import torch.nn.functional as F

from recbole.model.abstract_recommender import SequentialRecommender
from recbole.model.layers import TransformerEncoder
from recbole.model.sequential_recommender.scae_core import SCAEMixin


class SCAE_BERT4Rec(SCAEMixin, SequentialRecommender):
    def __init__(self, config, dataset):
        super(SCAE_BERT4Rec, self).__init__(config, dataset)
        self.n_layers = config["n_layers"]
        self.n_heads = config["n_heads"]
        self.hidden_size = config["hidden_size"]
        self.inner_size = config["inner_size"]
        self.hidden_dropout_prob = config["hidden_dropout_prob"]
        self.attn_dropout_prob = config["attn_dropout_prob"]
        self.hidden_act = config["hidden_act"]
        self.layer_norm_eps = config["layer_norm_eps"]
        self.initializer_range = config["initializer_range"]
        self.mask_ratio = config["mask_ratio"]
        self.mlm_weight = float(config["mlm_weight"]) if "mlm_weight" in config else 0.5

        self.MASK_ITEM_SEQ = config["MASK_ITEM_SEQ"]
        self.POS_ITEMS = config["POS_ITEMS"]
        self.MASK_INDEX = config["MASK_INDEX"]
        self.mask_token = self.n_items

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
        self.output_ffn = nn.Linear(self.hidden_size, self.hidden_size)
        self.output_gelu = nn.GELU()
        self.output_ln = nn.LayerNorm(self.hidden_size, eps=self.layer_norm_eps)

        self.apply(self._init_weights)
        self._init_scae_core(config, dataset, emb_dim=self.hidden_size, extra_tokens=1)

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

    def _forward_bidirectional(self, seq_tokens):
        L = seq_tokens.size(1)
        all_emb = self.get_all_emb()
        pos_ids = self.pos_ids_base[:, :L].expand_as(seq_tokens)
        input_emb = all_emb[seq_tokens] + self.position_embedding(pos_ids)
        input_emb = self.dropout(self.LayerNorm(input_emb))
        extended_attention_mask = self.get_attention_mask(seq_tokens, bidirectional=True)
        trm_output = self.trm_encoder(input_emb, extended_attention_mask, output_all_encoded_layers=True)
        ffn_output = self.output_gelu(self.output_ffn(trm_output[-1]))
        return self.output_ln(ffn_output)  # [B, L, H]

    def _append_mask_token(self, item_seq, item_seq_len):
        """Safely append [MASK] right after the last valid token without dropping short-seq history."""
        B, L = item_seq.shape
        device = item_seq.device
        # Expand width by 1 if L < max_seq_length so short chains (e.g. L=2) keep all tokens!
        if L < self.max_seq_length:
            out = torch.cat([item_seq, torch.zeros((B, 1), dtype=torch.long, device=device)], dim=1)
            mask_pos = item_seq_len.clamp(max=L)
            out[torch.arange(B, device=device), mask_pos] = self.mask_token
            return out, mask_pos
        # Standard L == max_seq_length case: append mask, shift left only when sequence is full
        full_mask = item_seq_len >= L
        out = item_seq.clone()
        # For non-full sequences: place mask directly at item_seq_len
        non_full = ~full_mask
        if non_full.any():
            b_nf = torch.where(non_full)[0]
            out[b_nf, item_seq_len[b_nf]] = self.mask_token
        # For full sequences (len == L): shift left by 1 and place mask at L-1
        if full_mask.any():
            b_f = torch.where(full_mask)[0]
            out[b_f, :-1] = item_seq[b_f, 1:]
            out[b_f, L - 1] = self.mask_token
        mask_pos = torch.where(full_mask, torch.full_like(item_seq_len, L - 1), item_seq_len)
        return out, mask_pos

    def _encode_user_state(self, item_seq, item_seq_len):
        masked_seq, mask_pos = self._append_mask_token(item_seq, item_seq_len)
        seq_out = self._forward_bidirectional(masked_seq)
        return self.gather_indexes(seq_out, mask_pos)

    def calculate_loss(self, interaction):
        # 1. Core SCAE next-item CE + OOF KD + 2-item Tail-Chain KD
        loss = self._scae_next_item_loss(interaction)

        # 2. Standard BERT4Rec Masked-LM auxiliary loss on masked positions
        if self.mlm_weight > 0.0 and self.MASK_ITEM_SEQ in interaction:
            masked_item_seq = interaction[self.MASK_ITEM_SEQ]
            pos_items = interaction[self.POS_ITEMS]
            masked_index = interaction[self.MASK_INDEX]
            seq_output = self._forward_bidirectional(masked_item_seq)  # [B, L, H]
            B, M = masked_index.shape
            b_idx = torch.arange(B, device=seq_output.device).unsqueeze(1).expand(B, M)
            gathered = seq_output[b_idx, masked_index.clamp(0, seq_output.size(1) - 1)]  # [B, M, H]
            item_emb = self.get_real_item_emb()
            logit_scale = (12.0 + 16.0 * self.tau_raw).clamp(min=1.0, max=40.0)
            logits = logit_scale * (F.normalize(gathered, dim=-1) @ F.normalize(item_emb, dim=-1).t())
            targets = (masked_index > 0).float().view(-1)
            denom = targets.sum().clamp(min=1.0)
            mlm_loss = (
                F.cross_entropy(logits.view(-1, self.n_items), pos_items.view(-1), reduction="none") * targets
            ).sum() / denom
            loss = loss + self.mlm_weight * mlm_loss
        return loss

    def predict(self, interaction):
        scores = self._scae_full_sort_predict(interaction)
        test_item = interaction[self.ITEM_ID]
        return scores[torch.arange(scores.size(0), device=scores.device), test_item]

    def full_sort_predict(self, interaction):
        return self._scae_full_sort_predict(interaction)
