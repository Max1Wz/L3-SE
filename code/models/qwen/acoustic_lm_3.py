import torch
import torch.nn as nn
from typing import Tuple
from transformers import AutoModel, Qwen3Config


class AcousticLM(nn.Module):
    """
    连续声学/语义特征 -> 多层码本声学 token 的 AR 模型（delay pattern 版本 + EOS + generate）。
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

        # audio vocab: 例如 8 * 1024
        self.audio_vocab_size = codebook_size * num_codebooks
        self.pad_id = self.audio_vocab_size
        self.bos_id = self.audio_vocab_size + 1
        self.eos_id = self.audio_vocab_size + 2
        self.vocab_size = self.audio_vocab_size + aug_vocab_size

        # Qwen backbone: 只用 transformer 主干
        cfg = Qwen3Config(vocab_size=1, **backbone_config)
        self.backbone = AutoModel.from_config(cfg, dtype=torch.bfloat16)
        # AcousticLM uses inputs_embeds, never text IDs.
        self.backbone.set_input_embeddings(None)
        if frozen_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
        hidden_size = self.backbone.config.hidden_size
        # self.backbone.config.use_cache = False

        # 连续特征 adapter: [acoustic, semantic] -> hidden_size
        self.audio_aco_linear = nn.Linear(d_in, d_in)
        self.audio_sem_linear = nn.Linear(d_in, d_in)
        self.audio_linear = nn.Linear(d_in * 2, hidden_size)

        # token embedding + 输出头
        self.token_embed = nn.Embedding(self.vocab_size, hidden_size).to(self.backbone.dtype)
        self.lm_head = nn.Linear(hidden_size, self.vocab_size).to(self.backbone.dtype)

        # ignore_index=pad_id，pad 的 target 不参与 loss
        self.loss_fct = nn.CrossEntropyLoss(ignore_index=self.pad_id)

    # ---------- 多码本 delay pattern 序列化 ----------

    def _shift_multi_codebook(self, tokens_raw: torch.Tensor) -> torch.Tensor:
        """
        tokens_raw: (B, T_audio_max, L)，每层在 [0, codebook_size)
        -> tokens_shifted: 每层在 [i*codebook_size, (i+1)*codebook_size)
        """
        B, T_a_max, L = tokens_raw.shape
        device = tokens_raw.device
        assert L == self.num_codebooks, "num_codebooks 不匹配"
        layer_offset = torch.arange(L, device=device).view(1, 1, L) * self.codebook_size
        return tokens_raw + layer_offset

    @staticmethod
    def _serialize_delay(tokens_shifted: torch.Tensor) -> torch.Tensor:
        """
        delay pattern 序列化：
          (B, T_audio_max, L) -> (B, T_audio_max * L)

        顺序：
          (t=0,l=0),(t=0,l=1)...(t=0,l=L-1),
          (t=1,l=0),(t=1,l=1)...(t=1,l=L-1), ...
        """
        B, T_a_max, L = tokens_shifted.shape
        return tokens_shifted.reshape(B, T_a_max * L)

    # ---------- forward（训练，含 EOS） ----------

    def forward(
        self,
        acoustic_embs: torch.Tensor,       # (B, 1024, T_frame_max)
        semantic_embs: torch.Tensor,       # (B, 1024, T_frame_max)
        frame_lengths: torch.Tensor,       # (B,)
        audio_tokens_raw: torch.Tensor,    # (B, L, T_audio_max)，pad 为 -1
        audio_token_lengths: torch.Tensor = None, # (B,)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        返回:
          logits_for_loss: (B, T_delay_total, vocab_size)
          loss: 标量
        """
        device = acoustic_embs.device
        B, C, T_frame_max = acoustic_embs.shape
        _, L, T_audio_max = audio_tokens_raw.shape

        assert C == 1024, "连续特征维度应为 1024"
        assert L == self.num_codebooks, "audio_tokens_raw 的第 2 维应为 num_codebooks"

        if audio_token_lengths is None:
            # 你的 downsample 比例按需要改，这里只是占位
            audio_token_lengths = frame_lengths // 4

        # 安全 clamp 一下长度（防止越界）
        frame_lengths = frame_lengths.clamp(min=0, max=T_frame_max)
        audio_token_lengths = audio_token_lengths.clamp(min=0, max=T_audio_max)

        # 先把多余声学 token 位置全设成 pad（-1）
        token_mask = (
            torch.arange(T_audio_max, device=device)[None, None, :]
            >= audio_token_lengths[:, None, None]
        )
        audio_tokens_raw = audio_tokens_raw.masked_fill(token_mask, -1)

        # 1) 连续特征：(B, C, T) -> (B, T, C) 再 cat
        acoustic = acoustic_embs.transpose(1, 2)  # (B, T_frame_max, C)
        semantic = semantic_embs.transpose(1, 2)  # (B, T_frame_max, C)
        acoustic = self.audio_aco_linear(acoustic)  # (B, T_frame_max, C)
        semantic = self.audio_sem_linear(semantic)  # (B, T_frame_max, C)
        x_cont = torch.cat([acoustic, semantic], dim=-1)  # (B, T_frame_max, 2C)
        x_cont = self.audio_linear(x_cont)                # (B, T_frame_max, hidden)

        # 2) 处理多码本声学 token: (B, L, T) -> (B, T, L)
        tokens_time = audio_tokens_raw.transpose(1, 2)     # (B, T_audio_max, L)
        pad_mask_code = tokens_time < 0                    # True 表示 pad
        tokens_time = tokens_time.clamp(min=0)             # pad 临时设为 0

        # 编码多码本 offset + flatten
        tokens_shifted = self._shift_multi_codebook(tokens_time)     # (B, T_audio_max, L)
        delay_tokens_no_eos = self._serialize_delay(tokens_shifted)  # (B, T_base)
        B2, T_base = delay_tokens_no_eos.shape
        assert B2 == B
        assert T_base == T_audio_max * L

        # 先把 pad 位置设成 pad_id
        pad_mask_flat = pad_mask_code.reshape(B, T_base)   # (B, T_base)
        delay_tokens_no_eos[pad_mask_flat] = self.pad_id

        # 每条样本真实的 “声学 token 数量”（不含 EOS）= audio_token_lengths[b] * num_codebooks
        token_lengths_flat = audio_token_lengths * self.num_codebooks  # (B,)
        # 理论上 <= T_base，这里再保险 clamp 一下
        token_lengths_flat = token_lengths_flat.clamp(min=0, max=T_base)

        # 3) 在 flatten 后的序列尾部多开一位，专门放 EOS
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

        # 现在 delay_tokens[b] 的结构是：
        # [ valid_tokens(长度 = token_lengths_flat[b]),
        #   EOS,
        #   PAD, PAD, ... ]

        # 4) Teacher forcing 对齐：
        #   input_ids:  [BOS, y_0, ..., y_{T-1}]
        #   target:     [y_0, ..., y_{T-1}, EOS]
        T_delay = delay_tokens.size(1)  # = T_delay_total

        # target 就是整条 delay_tokens（含 EOS + PAD）
        target = delay_tokens                                           # (B, T_delay)

        # input 去掉最后一个 token，再在最前面加 BOS
        bos_ids = torch.full((B, 1), self.bos_id, dtype=torch.long, device=device)
        input_ids = torch.cat([bos_ids, delay_tokens[:, :-1]], dim=1)   # (B, T_delay)

        input_embs = self.token_embed(input_ids)                        # (B, T_delay, H)

        # 5) attention_mask 的构造

        # 连续部分 mask: (B, T_frame_max)
        frame_positions = torch.arange(T_frame_max, device=device).unsqueeze(0)  # (1, T_frame_max)
        frame_mask = frame_positions < frame_lengths.view(-1, 1)                 # True 为有效帧

        # token 部分 mask: 只让 [BOS + 有效 token + EOS] 参与注意力
        # 有效 token+EOS 的长度 = token_lengths_flat + 1
        token_effective_len = token_lengths_flat + 1                              # (B,)
        token_positions = torch.arange(T_delay, device=device).unsqueeze(0)       # (1, T_delay)
        token_mask = token_positions < token_effective_len.view(-1, 1)            # (B, T_delay)

        # HF 的 attention_mask 语义：1/True = 可见，0/False = mask
        attn_mask = torch.cat([frame_mask, token_mask], dim=1).to(self.backbone.dtype)                    # (B, T_frame_max + T_delay)
        assert attn_mask.shape[1] == x_cont.size(1) + input_embs.size(1)

        # 拼接连续特征 + token embedding 喂给 Qwen
        inputs_embeds = torch.cat([x_cont, input_embs], dim=1)                    # (B, total_len, H)
        inputs_embeds = inputs_embeds.to(self.backbone.dtype)

        # 6) Qwen backbone + 输出头
        outputs = self.backbone(
            inputs_embeds=inputs_embeds,
            attention_mask=attn_mask,
        )
        hidden = outputs.last_hidden_state                                        # (B, total_len, H)

        # 只取 token 段对应的 hidden（最后 T_delay 个位置）
        hidden_tokens = hidden[:, -T_delay:, :]                                   # (B, T_delay, H)
        logits_for_loss = self.lm_head(hidden_tokens)                             # (B, T_delay, V)

        # 7) 计算 CE loss：logits 和 target 逐位对齐
        loss = self.loss_fct(
            logits_for_loss.reshape(-1, self.vocab_size),
            target.reshape(-1),
        )

        return logits_for_loss, loss

    # ---------- generate（推理，基于 EOS 停止） ----------

    @torch.no_grad()
    def generate(
        self,
        acoustic_embs: torch.Tensor,       # (B, 1024, T_frame_max)
        semantic_embs: torch.Tensor,       # (B, 1024, T_frame_max)
        frame_lengths: torch.Tensor,       # (B,)
        max_steps: int = 4096,
    ) -> torch.Tensor:
        """
        基于连续特征自回归生成 delay pattern 序列（包含 EOS，后续你可以自行截断到 EOS 为止）。

        返回:
          gen_tokens: (B, T_gen)  # 不包含 BOS，内部含 EOS 和可能的 PAD
        """
        # self.backbone.config.use_cache = True
        device = acoustic_embs.device
        B, C, T_frame_max = acoustic_embs.shape

        # 连续特征预处理
        acoustic = acoustic_embs.transpose(1, 2)
        semantic = semantic_embs.transpose(1, 2)
        acoustic = self.audio_aco_linear(acoustic)
        semantic = self.audio_sem_linear(semantic)
        x_cont = self.audio_linear(torch.cat([acoustic, semantic], dim=-1))  # (B, T_frame_max, H)

        # 初始 token 序列：只含 BOS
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

            # 拼接输入
            inputs_embeds = torch.cat([x_cont, token_embs], dim=1).to(self.backbone.dtype)     # (B, total_len, H)

            outputs = self.backbone(
                inputs_embeds=inputs_embeds,
                attention_mask=attn_mask,
            )
            hidden = outputs.last_hidden_state                         # (B, total_len, H)
            last_hidden = hidden[:, -1, :]                             # (B, H)
            logits = self.lm_head(last_hidden)                         # (B, V)

            next_token = torch.argmax(logits, dim=-1)                  # (B,)

            # 已经 finished 的样本后续都塞 PAD
            next_token = torch.where(
                finished,
                torch.full_like(next_token, self.pad_id),
                next_token,
            )

            # 如果这一步预测到 EOS，则标记为 finished
            finished |= next_token.eq(self.eos_id)

            # 追加到序列
            generated = torch.cat([generated, next_token.unsqueeze(1)], dim=1)

            # 如果所有样本都已生成 EOS，提前退出
            if finished.all():
                break

        # 去掉最前面的 BOS，只保留 [y_0, ..., y_{T-1}, EOS, PAD...]
        gen_tokens = generated[:, 1:]
        return gen_tokens

    def unflatten_and_unshift_delay_tokens(
        self,
        gen_tokens: torch.Tensor,   # (B, T_gen)
    ) -> torch.Tensor:
        """
        将 generate() 输出的 delay_tokens 反解码为多码本形式：

        输入:
        gen_tokens: (B, T_gen)
            每个元素 ∈ [0, audio_vocab_size+2]
            含 EOS / PAD

        输出:
        audio_tokens: (B, L, T_audio_out)
            每层 token ∈ [0, codebook_size)
        """

        device = gen_tokens.device
        B, T_gen = gen_tokens.shape
        L = self.num_codebooks
        V = self.codebook_size
        pad_id = self.pad_id
        eos_id = self.eos_id

        # ---------- 1. 逐条样本截断到 EOS 之前 ----------
        audio_tokens_list = []

        for b in range(B):
            seq = gen_tokens[b]

            # 找 EOS 位置
            eos_pos = (seq == eos_id).nonzero(as_tuple=False)
            if eos_pos.numel() > 0:
                eos_idx = eos_pos[0, 0].item()
                seq = seq[:eos_idx]   # ✅ 严格截断到 EOS 之前
            else:
                # 没预测出 EOS，则完全使用（推理异常兜底）
                seq = seq[seq != pad_id]

            # 去掉 PAD
            seq = seq[seq != pad_id]

            # ---------- 2. 确保长度能被 L 整除 ----------
            T_flat = (seq.numel() // L) * L
            seq = seq[:T_flat]

            # ---------- 3. 反 reshape： (T_flat) -> (T_audio, L) ----------
            T_audio = T_flat // L
            seq = seq.view(T_audio, L)

            # ---------- 4. 逆 shift：每一层减去 layer_offset ----------
            layer_offset = torch.arange(L, device=device).view(1, L) * V
            seq_unshifted = seq - layer_offset

            # ---------- 5. clamp 到 [0, V-1] 保证安全 ----------
            seq_unshifted = seq_unshifted.clamp(min=0, max=V-1)

            # (T_audio, L) -> (L, T_audio)
            audio_tokens_list.append(seq_unshifted.transpose(0, 1))

        # ---------- 6. batch 级 pad 成统一长度 ----------
        max_T = max(x.shape[1] for x in audio_tokens_list)

        audio_tokens = torch.full(
            (B, L, max_T),
            fill_value=0,   # 这里一般用 0 即可，decoder 通常只看长度
            dtype=torch.long,
            device=device
        )

        for b in range(B):
            T_b = audio_tokens_list[b].shape[1]
            audio_tokens[b, :, :T_b] = audio_tokens_list[b]

        return audio_tokens
