import torch
import torch.nn as nn
from typing import Tuple
from transformers import AutoModel, Qwen3Config


class AcousticLM(nn.Module):
    """
    Autoregressive model mapping continuous acoustic and semantic features to
    multi-codebook acoustic tokens (delay pattern version with EOS and generate).
    """

    def __init__(
        self,
        backbone_config: dict,
        codebook_size: int = 1024,
        num_codebooks: int = 8,
        d_in: int = 1024,
        aug_vocab_size: int = 3,  # pad, bos, eos
        frozen_backbone: bool = False,
    ):
        super().__init__()
        self.codebook_size = codebook_size
        self.num_codebooks = num_codebooks

        # audio vocab: e.g. 8 * 1024
        self.audio_vocab_size = codebook_size * num_codebooks
        self.pad_id = self.audio_vocab_size
        self.bos_id = self.audio_vocab_size + 1
        self.eos_id = self.audio_vocab_size + 2
        self.vocab_size = self.audio_vocab_size + aug_vocab_size

        # Qwen backbone: transformer only
        cfg = Qwen3Config(vocab_size=1, **backbone_config)
        self.backbone = AutoModel.from_config(cfg, dtype=torch.bfloat16)
        # AcousticLM uses inputs_embeds, never text IDs.
        self.backbone.set_input_embeddings(None)
        if frozen_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
        hidden_size = self.backbone.config.hidden_size
        # self.backbone.config.use_cache = False

        # continuous feature adapter: [acoustic, semantic] -> hidden_size
        self.audio_aco_linear = nn.Linear(d_in, d_in)
        self.audio_sem_linear = nn.Linear(d_in, d_in)
        self.audio_linear = nn.Linear(d_in * 2, hidden_size)

        # token embedding and output head
        self.token_embed = nn.Embedding(self.vocab_size, hidden_size).to(self.backbone.dtype)
        self.lm_head = nn.Linear(hidden_size, self.vocab_size).to(self.backbone.dtype)

        # ignore_index=pad_id: padded targets do not contribute to the loss
        self.loss_fct = nn.CrossEntropyLoss(ignore_index=self.pad_id)

    # ---------- multi-codebook delay pattern serialization ----------

    def _shift_multi_codebook(self, tokens_raw: torch.Tensor) -> torch.Tensor:
        """
        tokens_raw: (B, T_audio_max, L), each layer in [0, codebook_size)
        -> tokens_shifted: layer i in [i*codebook_size, (i+1)*codebook_size)
        """
        B, T_a_max, L = tokens_raw.shape
        device = tokens_raw.device
        assert L == self.num_codebooks, "num_codebooks does not match"
        layer_offset = torch.arange(L, device=device).view(1, 1, L) * self.codebook_size
        return tokens_raw + layer_offset

    @staticmethod
    def _serialize_delay(tokens_shifted: torch.Tensor) -> torch.Tensor:
        """
        delay pattern serialization:
          (B, T_audio_max, L) -> (B, T_audio_max * L)

        Order:
          (t=0,l=0),(t=0,l=1)...(t=0,l=L-1),
          (t=1,l=0),(t=1,l=1)...(t=1,l=L-1), ...
        """
        B, T_a_max, L = tokens_shifted.shape
        return tokens_shifted.reshape(B, T_a_max * L)

    # ---------- forward (training, with EOS) ----------

    def forward(
        self,
        acoustic_embs: torch.Tensor,       # (B, 1024, T_frame_max)
        semantic_embs: torch.Tensor,       # (B, 1024, T_frame_max)
        frame_lengths: torch.Tensor,       # (B,)
        audio_tokens_raw: torch.Tensor,    # (B, L, T_audio_max), pad is -1
        audio_token_lengths: torch.Tensor = None, # (B,)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
          logits_for_loss: (B, T_delay_total, vocab_size)
          loss: scalar
        """
        device = acoustic_embs.device
        B, C, T_frame_max = acoustic_embs.shape
        _, L, T_audio_max = audio_tokens_raw.shape

        assert C == 1024, "Continuous feature dimension must be 1024"
        assert L == self.num_codebooks, "Dimension 2 of audio_tokens_raw must be num_codebooks"

        if audio_token_lengths is None:
            # Adjust the downsample ratio as needed; this is a placeholder.
            audio_token_lengths = frame_lengths // 4

        # Safe length clamp to avoid out-of-range indexing
        frame_lengths = frame_lengths.clamp(min=0, max=T_frame_max)
        audio_token_lengths = audio_token_lengths.clamp(min=0, max=T_audio_max)

        # Mark all excess acoustic token positions as pad (-1)
        token_mask = (
            torch.arange(T_audio_max, device=device)[None, None, :]
            >= audio_token_lengths[:, None, None]
        )
        audio_tokens_raw = audio_tokens_raw.masked_fill(token_mask, -1)

        # 1) Continuous features: (B, C, T) -> (B, T, C), then concatenate
        acoustic = acoustic_embs.transpose(1, 2)  # (B, T_frame_max, C)
        semantic = semantic_embs.transpose(1, 2)  # (B, T_frame_max, C)
        acoustic = self.audio_aco_linear(acoustic)  # (B, T_frame_max, C)
        semantic = self.audio_sem_linear(semantic)  # (B, T_frame_max, C)
        x_cont = torch.cat([acoustic, semantic], dim=-1)  # (B, T_frame_max, 2C)
        x_cont = self.audio_linear(x_cont)                # (B, T_frame_max, hidden)

        # 2) Multi-codebook acoustic tokens: (B, L, T) -> (B, T, L)
        tokens_time = audio_tokens_raw.transpose(1, 2)     # (B, T_audio_max, L)
        pad_mask_code = tokens_time < 0                    # True means pad
        tokens_time = tokens_time.clamp(min=0)             # temporarily set pad to 0

        # Encode multi-codebook offsets and flatten
        tokens_shifted = self._shift_multi_codebook(tokens_time)     # (B, T_audio_max, L)
        delay_tokens_no_eos = self._serialize_delay(tokens_shifted)  # (B, T_base)
        B2, T_base = delay_tokens_no_eos.shape
        assert B2 == B
        assert T_base == T_audio_max * L

        # Set pad positions to pad_id
        pad_mask_flat = pad_mask_code.reshape(B, T_base)   # (B, T_base)
        delay_tokens_no_eos[pad_mask_flat] = self.pad_id

        # Number of real acoustic tokens per sample (without EOS) = audio_token_lengths[b] * num_codebooks
        token_lengths_flat = audio_token_lengths * self.num_codebooks  # (B,)
        # Theoretically <= T_base; clamp again for safety
        token_lengths_flat = token_lengths_flat.clamp(min=0, max=T_base)

        # 3) Reserve one extra position at the end for EOS
        T_delay_total = T_base + 1

        delay_tokens = torch.full(
        (B, T_delay_total),
        self.pad_id,
        dtype=torch.long,
        device=device
        )

        delay_tokens[:, :T_base] = delay_tokens_no_eos

        batch_ids = torch.arange(B, device=device)
        delay_tokens[batch_ids, token_lengths_flat] = self.eos_id

        # Structure of delay_tokens[b]:
        # [ valid_tokens(length = token_lengths_flat[b]),
        #   EOS,
        #   PAD, PAD, ... ]

        # 4) Teacher forcing alignment:
        #   input_ids:  [BOS, y_0, ..., y_{T-1}]
        #   target:     [y_0, ..., y_{T-1}, EOS]
        T_delay = delay_tokens.size(1)  # = T_delay_total

        # target is the full delay_tokens (including EOS and PAD)
        target = delay_tokens                                           # (B, T_delay)

        # input drops the last token and prepends BOS
        bos_ids = torch.full((B, 1), self.bos_id, dtype=torch.long, device=device)
        input_ids = torch.cat([bos_ids, delay_tokens[:, :-1]], dim=1)   # (B, T_delay)

        input_embs = self.token_embed(input_ids)                        # (B, T_delay, H)

        # 5) Build attention_mask

        # Continuous-part mask: (B, T_frame_max)
        frame_positions = torch.arange(T_frame_max, device=device).unsqueeze(0)  # (1, T_frame_max)
        frame_mask = frame_positions < frame_lengths.view(-1, 1)                 # True means valid frame

        # Token-part mask: only [BOS + valid tokens + EOS] attend
        # Length of valid tokens plus EOS = token_lengths_flat + 1
        token_effective_len = token_lengths_flat + 1                              # (B,)
        token_positions = torch.arange(T_delay, device=device).unsqueeze(0)       # (1, T_delay)
        token_mask = token_positions < token_effective_len.view(-1, 1)            # (B, T_delay)

        # HF attention_mask semantics: 1/True = visible, 0/False = masked
        attn_mask = torch.cat([frame_mask, token_mask], dim=1).to(self.backbone.dtype)                    # (B, T_frame_max + T_delay)
        assert attn_mask.shape[1] == x_cont.size(1) + input_embs.size(1)

        # Concatenate continuous features and token embeddings for Qwen
        inputs_embeds = torch.cat([x_cont, input_embs], dim=1)                    # (B, total_len, H)
        inputs_embeds = inputs_embeds.to(self.backbone.dtype)

        # 6) Qwen backbone and output head
        outputs = self.backbone(
            inputs_embeds=inputs_embeds,
            attention_mask=attn_mask,
        )
        hidden = outputs.last_hidden_state                                        # (B, total_len, H)

        # Take only the hidden states for the token segment (last T_delay positions)
        hidden_tokens = hidden[:, -T_delay:, :]                                   # (B, T_delay, H)
        logits_for_loss = self.lm_head(hidden_tokens)                             # (B, T_delay, V)

        # 7) Compute CE loss: logits and targets are aligned position by position
        loss = self.loss_fct(
            logits_for_loss.reshape(-1, self.vocab_size),
            target.reshape(-1),
        )

        return logits_for_loss, loss

    # ---------- generate (inference, stops on EOS) ----------

    @torch.no_grad()
    def generate(
        self,
        acoustic_embs: torch.Tensor,       # (B, 1024, T_frame_max)
        semantic_embs: torch.Tensor,       # (B, 1024, T_frame_max)
        frame_lengths: torch.Tensor,       # (B,)
        max_steps: int = 4096,
    ) -> torch.Tensor:
        """
        Autoregressively generate a delay pattern sequence from the continuous features
        (includes EOS; truncate to EOS before use).

        Returns:
          gen_tokens: (B, T_gen)  # excludes BOS, includes EOS and possibly PAD
        """
        # self.backbone.config.use_cache = True
        device = acoustic_embs.device
        B, C, T_frame_max = acoustic_embs.shape

        # Preprocess continuous features
        acoustic = acoustic_embs.transpose(1, 2)
        semantic = semantic_embs.transpose(1, 2)
        acoustic = self.audio_aco_linear(acoustic)
        semantic = self.audio_sem_linear(semantic)
        x_cont = self.audio_linear(torch.cat([acoustic, semantic], dim=-1))  # (B, T_frame_max, H)

        # Initial token sequence: BOS only
        generated = torch.full(
            (B, 1), self.bos_id,
            dtype=torch.long, device=device
        )  # (B, T_tok)
        finished = torch.zeros(B, dtype=torch.bool, device=device)

        for _ in range(max_steps):
            # token embedding
            token_embs = self.token_embed(generated)  # (B, T_tok, H)

            # attention_mask
            frame_positions = torch.arange(T_frame_max, device=device).unsqueeze(0)
            frame_mask = frame_positions < frame_lengths.view(-1, 1)   # (B, T_frame_max)

            token_mask = torch.ones(B, generated.size(1), dtype=torch.bool, device=device)
            attn_mask = torch.cat([frame_mask, token_mask], dim=1).to(self.backbone.dtype)     # (B, T_frame_max + T_tok)

            # Concatenate inputs
            inputs_embeds = torch.cat([x_cont, token_embs], dim=1).to(self.backbone.dtype)     # (B, total_len, H)

            outputs = self.backbone(
                inputs_embeds=inputs_embeds,
                attention_mask=attn_mask,
            )
            hidden = outputs.last_hidden_state                         # (B, total_len, H)
            last_hidden = hidden[:, -1, :]                             # (B, H)
            logits = self.lm_head(last_hidden)                         # (B, V)

            next_token = torch.argmax(logits, dim=-1)                  # (B,)

            # Samples that are already finished emit PAD
            next_token = torch.where(
                finished,
                torch.full_like(next_token, self.pad_id),
                next_token,
            )

            # Mark samples that predicted EOS at this step as finished
            finished |= next_token.eq(self.eos_id)

            # Append to the sequence
            generated = torch.cat([generated, next_token.unsqueeze(1)], dim=1)

            # Stop early if every sample has generated EOS
            if finished.all():
                break

        # Drop the leading BOS; keep [y_0, ..., y_{T-1}, EOS, PAD...]
        gen_tokens = generated[:, 1:]
        return gen_tokens

    def unflatten_and_unshift_delay_tokens(
        self,
        gen_tokens: torch.Tensor,   # (B, T_gen)
    ) -> torch.Tensor:
        """
        Decode the delay_tokens returned by generate() back to the multi-codebook form.

        Input:
        gen_tokens: (B, T_gen)
            Each element in [0, audio_vocab_size+2], including EOS and PAD

        Output:
        audio_tokens: (B, L, T_audio_out)
            Each layer token in [0, codebook_size)
        """

        device = gen_tokens.device
        B, T_gen = gen_tokens.shape
        L = self.num_codebooks
        V = self.codebook_size
        pad_id = self.pad_id
        eos_id = self.eos_id

        # ---------- 1. Truncate each sample before EOS ----------
        audio_tokens_list = []

        for b in range(B):
            seq = gen_tokens[b]

            # Find the EOS position
            eos_pos = (seq == eos_id).nonzero(as_tuple=False)
            if eos_pos.numel() > 0:
                eos_idx = eos_pos[0, 0].item()
                seq = seq[:eos_idx]   # Truncate strictly before EOS
            else:
                # No EOS predicted: use the sequence as is (fallback for unusual generations)
                seq = seq[seq != pad_id]

            # Remove padding
            seq = seq[seq != pad_id]

            # ---------- 2. Make the length divisible by L ----------
            T_flat = (seq.numel() // L) * L
            seq = seq[:T_flat]

            # ---------- 3. Reshape: (T_flat) -> (T_audio, L) ----------
            T_audio = T_flat // L
            seq = seq.view(T_audio, L)

            # ---------- 4. Inverse shift: subtract layer_offset from each layer ----------
            layer_offset = torch.arange(L, device=device).view(1, L) * V
            seq_unshifted = seq - layer_offset

            # ---------- 5. Clamp to [0, V-1] for safety ----------
            seq_unshifted = seq_unshifted.clamp(min=0, max=V-1)

            # (T_audio, L) -> (L, T_audio)
            audio_tokens_list.append(seq_unshifted.transpose(0, 1))

        # ---------- 6. Pad to a common length across the batch ----------
        max_T = max(x.shape[1] for x in audio_tokens_list)

        audio_tokens = torch.full(
            (B, L, max_T),
            fill_value=0,   # 0 is generally fine; the decoder only uses the length
            dtype=torch.long,
            device=device
        )

        for b in range(B):
            T_b = audio_tokens_list[b].shape[1]
            audio_tokens[b, :, :T_b] = audio_tokens_list[b]

        return audio_tokens
