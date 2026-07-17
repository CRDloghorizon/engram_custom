"""
================================================================================
[Engram Architecture Demo Implementation] —— 详细注释版

DISCLAIMER:
1. Demo Purpose Only:
   This code is a demonstration version intended to illustrate the core logic and
   data flow of the Engram module.

2. Production Readiness:
   This implementation requires further optimization for actual production use
   (e.g., custom CUDA kernels, distributed training support).

3. Simplifications:
   Standard components (Normalization, Attention, MoE) and complex Hyper-connection
   mechanisms are omitted or mocked in this version to focus exclusively on the
   Engram module implementation.
================================================================================

【整体架构说明】
Engram 模块本质上是一种"记忆增强"机制，通过 n-gram 哈希将局部 token 共现模式
映射为额外的 key/value 表示，并以"门控乘 + 残差加"的方式注入到 Transformer 主干
的 Hyper-Connection 通道中。

关键超参（来自 EngramConfig / BackBoneConfig）:
    engram_vocab_size   = [646400, 646400]   # n=2 / n=3 两个 n-gram 的词表规模上限
    max_ngram_size      = 3                  # 最大 n-gram 长度（含 2-gram 和 3-gram）
    n_embed_per_ngram   = 512                # 每个 n-gram 的总嵌入维度（所有 head 之和）
    n_head_per_ngram    = 8                  # 每个 n-gram 的多头哈希头数
    layer_ids           = [1, 15]            # 在哪些 Transformer 层挂载 Engram
    pad_id              = 2                  # padding token id（原词表）
    kernel_size         = 4                  # ShortConv 的卷积核大小
    backbone.hidden_size = 1024              # 主干隐藏维度 D
    backbone.hc_mult     = 4                 # Hyper-Connection 通道数 G
    backbone.vocab_size  = 129280            # 主干词表大小
    backbone.num_layers  = 30                # 主干层数
================================================================================
"""

"""
pip install torch numpy transformers sympy
"""

## built-in
from typing import List
from dataclasses import dataclass, field
import math

## third-party
from sympy import isprime
import numpy as np
import torch
import torch.nn as nn
from transformers import AutoTokenizer
from tokenizers import normalizers, Regex

@dataclass
class EngramConfig:
    # Engram 自身配置：定义 n-gram 哈希词表规模、嵌入维度、挂载层等
    tokenizer_name_or_path: str = "deepseek-ai/DeepSeek-V3"
    engram_vocab_size: List[int] = field(default_factory=lambda: [129280*5, 129280*5])  # [n=2 词表上限, n=3 词表上限]
    max_ngram_size: int = 3             # 最大 n-gram 长度，会生成 2-gram 与 3-gram
    n_embed_per_ngram: int = 512        # 每个 n-gram 的总嵌入维度（被 8 个 head 平分 → 每 head 64 维）
    n_head_per_ngram: int = 8           # 每个 n-gram 的哈希头数 H
    layer_ids: List[int] = field(default_factory=lambda: [1, 15])  # 在第 1、15 层挂载 Engram
    pad_id: int = 2                     # 原词表中的 pad id，用于 n-gram 移位时填充左侧
    seed: int = 0                       # 控制每层哈希乘数的随机种子
    kernel_size: int = 4                # ShortConv 卷积核大小
    
@dataclass
class BackBoneConfig:
    # 主干 Transformer 配置
    hidden_size: int = 1024     # 隐藏维度 D
    hc_mult: int = 4            # Hyper-Connection 通道数 G（主干张量第 3 维）
    vocab_size: int = 129280    # 词表大小 V
    num_layers: int = 30        # Transformer 层数
    
engram_cfg = EngramConfig()
backbone_config = BackBoneConfig()

# =====================================================================
# CompressedTokenizer：将原词表通过 NFKC+NFD+去重 归并到一个更小的"压缩词表"
# 目的：让 n-gram 哈希在更紧凑的 token 空间上进行，减少哈希碰撞并提升覆盖率
# =====================================================================
class CompressedTokenizer:
    def __init__(
        self,
        tokenizer_name_or_path,
    ):
        # 加载原始 tokenizer（DeepSeek-V3）
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name_or_path, trust_remote_code=True)
        
        # 构建文本归一化器：NFKC+NFD 合并等价字符 → 去重音 → 小写 → 合并空白
        SENTINEL = "\uE000"
        self.normalizer = normalizers.Sequence([
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), SENTINEL),  # 保护单独的空格不被 Strip 去掉
            normalizers.Strip(),
            normalizers.Replace(SENTINEL, " "),
        ])
        
        # 构建 old_id → new_id 的查找表，以及压缩后的词表大小
        self.lookup_table, self.num_new_token = self._build_lookup_table()
    
    def __len__(self):
        return self.num_new_token
    
    def _build_lookup_table(self):
        """
        遍历原词表每个 token，对其 decode 文本做归一化，归一化后相同的 token 合并到同一个 new_id。
        输出: lookup_table — shape [V_orig] int64，lookup_table[old_id] = new_id
              num_new_token — 压缩后词表大小 V_comp
        """
        old2new = {}
        key2new = {}          
        new_tokens = []

        vocab_size = len(self.tokenizer)              # V_orig = 129280
        for tid in range(vocab_size):
            text = self.tokenizer.decode([tid], skip_special_tokens=False)
            
            if "�" in text:
                # 解码出乱码（往往是字节级 token），直接用原 token 字符串作为 key
                key = self.tokenizer.convert_ids_to_tokens(tid)
            else:
                # 正常 token：用归一化后的字符串作为 key，使"大小写/重音/空白"差异被合并
                norm = self.normalizer.normalize_str(text)
                key = norm if norm else text

            nid = key2new.get(key)
            if nid is None:
                nid = len(new_tokens)
                key2new[key] = nid
                new_tokens.append(key)
            old2new[tid] = nid
        
        # 拼成 numpy 查找表：shape [V_orig]，元素 ∈ [0, V_comp)
        lookup = np.empty(vocab_size, dtype=np.int64)
        for tid in range(vocab_size):
            lookup[tid] = old2new[tid]

        return lookup, len(new_tokens)
    
    def _compress(self, input_ids):
        """
        将原 token id 数组映射到压缩词表 id。
        输入 input_ids: 任意形状的 int 数组（含负数视为无效，不映射）
        输出: 同形状的 int64 数组，正值被替换为压缩 id
        """
        arr = np.asarray(input_ids, dtype=np.int64)
        pos_mask = arr >= 0
        out = arr.copy()
        valid_ids = arr[pos_mask]
        out[pos_mask] = self.lookup_table[valid_ids]
        return out   
    
    def __call__(self, input_ids):
        return self._compress(input_ids)
            
# =====================================================================
# ShortConv：分组深度 1D 卷积 + RMSNorm + SiLU，对 Engram 输出做局部时序平滑
# 作用：让 n-gram 记忆信号在时间维度上做核大小为 kernel_size 的因果卷积混合
# =====================================================================
class ShortConv(nn.Module):
    def __init__(
        self, 
        hidden_size: int,          # D = 1024（单通道维度）
        kernel_size: int = 4, 
        dilation: int = 1, 
        norm_eps: float = 1e-5,
        hc_mult: int = 4,          # G = 4，Hyper-Connection 通道数
        activation: bool = True,
    ):
        super().__init__()
        self.hc_mult = hc_mult
        self.activation = activation
        
        # 总通道数 = D * G = 1024 * 4 = 4096
        # 用 groups=total_channels 的深度可分离卷积：每个通道独立卷积，参数量极小
        total_channels = hidden_size * hc_mult
        self.conv = nn.Conv1d(
            in_channels=total_channels,
            out_channels=total_channels,
            kernel_size=kernel_size,
            groups=total_channels,                   # 深度可分离：每通道独立
            bias=False,
            padding=(kernel_size - 1) * dilation,    # 因果卷积：左侧 padding，输出再裁剪
            dilation=dilation,
        )

        # 每个 hc 通道组单独配一个 RMSNorm（共 G=4 个）
        self.norms = nn.ModuleList([
            nn.RMSNorm(hidden_size, eps=norm_eps) 
            for _ in range(hc_mult)
        ])
        
        if self.activation:
            self.act_fn = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        输入  x: [B, L, G, D]   即 [B, L, 4, 1024]
        输出  y: [B, L, G, D]   同形状
        """
        B, T, G, C = x.shape                          # B=batch, T=L, G=4, C=1024
        
        assert G == self.hc_mult, f"Input groups {G} != hc_mult {self.hc_mult}"

        # 1) 对每个 hc 通道组单独做 RMSNorm：[B, L, D] → [B, L, D]
        normed_chunks = []
        for i in range(G):
            chunk = x[:, :, i, :]                     # [B, L, D]
            normed_chunks.append(self.norms[i](chunk))
        
        # 2) 拼回 [B, L, G*D] = [B, L, 4096]
        x_norm = torch.cat(normed_chunks, dim=-1)
        # 3) 转置为 [B, G*D, L] = [B, 4096, L] 以适配 Conv1d 的 (B, C, T) 约定
        x_bct = x_norm.transpose(1, 2)
        # 4) 因果 1D 卷积：核大小 4，dilation=3（=max_ngram_size），感受野 = 1+(4-1)*3 = 10
        #    输出仍为 [B, 4096, L_padded]，再裁剪到原长度 L
        y_bct = self.conv(x_bct)
        y_bct = y_bct[..., :T]                         # 裁掉右侧 padding，保证因果性

        # 5) SiLU 激活：x * sigmoid(x)，逐元素
        if self.activation:
            y_bct = self.act_fn(y_bct)
        # 6) 转回 [B, L, G*D] 并 reshape 为 [B, L, G, D]
        y = y_bct.transpose(1, 2).view(B, T, G, C).contiguous()
        
        return y
    
def find_next_prime(start, seen_primes):
    """从 start+1 开始找下一个未被使用过的素数，用于为每个哈希头分配互不相同的模数。"""
    candidate = start + 1
    while True:
        if isprime(candidate) and candidate not in seen_primes:
            return candidate
        candidate += 1

# =====================================================================
# NgramHashMapping：核心哈希映射模块
#   1) 把 input_ids 压缩到紧凑词表；
#   2) 对每个挂载层、每个 n-gram(n=2,3)、每个 head 生成一个哈希值；
#   3) 不同 head 使用不同的大素数取模 → 多头哈希降低碰撞。
# 最终输出: [B, L, H_total] 的哈希 id，其中 H_total = (max_ngram_size-1) * n_head_per_ngram = 2*8 = 16
# =====================================================================
class NgramHashMapping:
    def __init__(
        self, 
        engram_vocab_size,     # [646400, 646400]
        max_ngram_size,        # 3
        n_embed_per_ngram,     # 512
        n_head_per_ngram,      # 8
        layer_ids,             # [1, 15]
        tokenizer_name_or_path,
        pad_id,                # 2
        seed,                  # 0
    ):
        self.vocab_size_per_ngram = engram_vocab_size
        self.max_ngram_size = max_ngram_size
        self.n_embed_per_ngram = n_embed_per_ngram
        self.n_head_per_ngram = n_head_per_ngram
        self.pad_id = pad_id
        self.layer_ids = layer_ids

        # 1) 构建压缩 tokenizer，得到紧凑词表
        self.compressed_tokenizer = CompressedTokenizer(
            tokenizer_name_or_path=tokenizer_name_or_path
        )            
        self.tokenizer_vocab_size = len(self.compressed_tokenizer)   # V_comp
        # pad_id 也需要映射到压缩词表空间
        if self.pad_id is not None:
            self.pad_id = int(self.compressed_tokenizer.lookup_table[self.pad_id])

        # 2) 为每层生成一组随机奇数乘数 multipliers（长度 = max_ngram_size = 3）
        #    multipliers[k] 用于对移位 k 步的 token 做线性放大，再 XOR 混合
        max_long = np.iinfo(np.int64).max
        M_max = int(max_long // self.tokenizer_vocab_size)   # 防止乘法溢出
        half_bound = max(1, M_max // 2)
        PRIME_1 = 10007                                       # 层间种子偏移素数
        
        self.layer_multipliers = {}

        for layer_id in self.layer_ids:
            base_seed = int(seed + PRIME_1 * int(layer_id))   # 不同层用不同种子 → 不同哈希函数
            g = np.random.default_rng(base_seed)
            r = g.integers(
                low=0,
                high=half_bound,
                size=(self.max_ngram_size,),
                dtype=np.int64
            )
            multipliers = r * 2 + 1                           # 强制为奇数，避免偶数导致信息丢失
            self.layer_multipliers[layer_id] = multipliers    # shape [3]

        # 3) 为每个 (n-gram, head) 计算一个唯一的大素数作为取模词表大小
        self.vocab_size_across_layers = self.calculate_vocab_size_across_layers()

    def calculate_vocab_size_across_layers(self):
        """
        对每个 layer_id：
            对每个 n ∈ {2, 3}：
                为 n_head_per_ngram(=8) 个 head 各找一个素数（>= engram_vocab_size[n-2]）
        返回结构: { layer_id: [ [8 个素数 for n=2], [8 个素数 for n=3] ] }
        这些素数即每个 head 嵌入表的真实大小 N_{n,h}。
        """
        seen_primes = set()
        vocab_size_across_layers = {}
        
        for layer_id in self.layer_ids:
            all_ngram_vocab_sizes = []
            for ngram in range(2, self.max_ngram_size + 1):     # n=2, 3
                current_ngram_heads_sizes = []
                
                vocab_size = self.vocab_size_per_ngram[ngram - 2]   # 646400
                num_head = self.n_head_per_ngram                     # 8
                current_prime_search_start = vocab_size - 1
                
                for _ in range(num_head):
                    found_prime = find_next_prime(
                        current_prime_search_start, 
                        seen_primes
                    )
                    seen_primes.add(found_prime)                    # 全局去重，保证各 head 模数不同
                    current_ngram_heads_sizes.append(found_prime)
                    current_prime_search_start = found_prime
                
                all_ngram_vocab_sizes.append(current_ngram_heads_sizes)
            vocab_size_across_layers[layer_id] = all_ngram_vocab_sizes
            
        return vocab_size_across_layers

    def _get_ngram_hashes(
        self,
        input_ids: np.ndarray,    # [B, L]，压缩后的 token id
        layer_id: int,
    ) -> np.ndarray:
        """
        核心哈希函数：
            对每个 n-gram n∈{2,3}：
                mix = x[t] * m[0] XOR x[t-1] * m[1] XOR ... XOR x[t-(n-1)] * m[n-1]
                对每个 head j：head_hash = mix % prime_{n,j}
        输出: [B, L, 16] 的 int64 数组（2 个 n-gram × 8 head = 16 列）
        """
        x = np.asarray(input_ids, dtype=np.int64)
        B, T = x.shape

        multipliers = self.layer_multipliers[layer_id]   # [3]，3 个移位乘数

        def shift_k(k: int) -> np.ndarray:
            """将 x 沿时间轴向右移 k 步，左侧用 pad_id 填充，保持长度 T → 模拟 x[t-k]。"""
            if k == 0: return x
            shifted = np.pad(x, ((0, 0), (k, 0)),
                                mode='constant', constant_values=self.pad_id)[:, :T]
            return shifted

        # base_shifts[k] = x[t-k]，k=0,1,2，shape 均为 [B, L]
        base_shifts = [shift_k(k) for k in range(self.max_ngram_size)]

        all_hashes = []
        
        for n in range(2, self.max_ngram_size + 1):       # n=2, n=3
            n_gram_index = n - 2
            tokens = base_shifts[:n]                       # 取前 n 个移位序列
            # 多项式哈希：mix = Σ_k (x[t-k] * m[k]) 通过 XOR 累加
            mix = (tokens[0] * multipliers[0])
            for k in range(1, n):
                mix = np.bitwise_xor(mix, tokens[k] * multipliers[k])
            num_heads_for_this_ngram = self.n_head_per_ngram          # 8
            head_vocab_sizes = self.vocab_size_across_layers[layer_id][n_gram_index]  # 8 个素数
            
            for j in range(num_heads_for_this_ngram):
                mod = int(head_vocab_sizes[j])
                head_hash = mix % mod                                 # [B, L]
                all_hashes.append(head_hash.astype(np.int64, copy=False))
        
        # 沿新轴堆叠: [B, L, 16]
        return np.stack(all_hashes, axis=2)

    def hash(self, input_ids):
        """
        输入 input_ids: numpy 数组或列表，shape [B, L]（原词表 id）
        输出: { layer_id: [B, L, 16] int64 } 字典
        """
        input_ids = self.compressed_tokenizer(input_ids)   # 先压缩到紧凑词表
        hash_ids_for_all_layers = {}
        for layer_id in self.layer_ids:
            hash_ids_for_all_layers[layer_id] = self._get_ngram_hashes(input_ids, layer_id=layer_id)
        return hash_ids_for_all_layers

# =====================================================================
# MultiHeadEmbedding：把 16 个 head 的哈希 id 各自查表成 64 维向量
# 实现技巧：把所有 head 的嵌入表拼接成一张大表，用 offset 区分 head
# =====================================================================
class MultiHeadEmbedding(nn.Module):
    def __init__(self, list_of_N: List[int], D: int):
        """
        list_of_N: 各 head 的词表大小 [N_0, N_1, ..., N_15]（16 个素数）
        D: 每个 head 的嵌入维度 = 64
        """
        super().__init__()
        self.num_heads = len(list_of_N)        # 16
        self.embedding_dim = D                 # 64
        
        # 计算每个 head 在合并大表中的起始偏移：offsets[h] = Σ_{i<h} N_i
        offsets = [0]
        for n in list_of_N[:-1]:
            offsets.append(offsets[-1] + n)
        
        self.register_buffer("offsets", torch.tensor(offsets, dtype=torch.long))   # [16]
        
        # 合并的大嵌入表: 行数 = Σ N_i，列数 = D = 64
        total_N = sum(list_of_N)
        self.embedding = nn.Embedding(num_embeddings=total_N, embedding_dim=D)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        输入  input_ids: [B, L, 16]   每个 head 一个哈希 id
        输出  output:    [B, L, 16, 64] 每个 head 查表得到 64 维向量
        机制: 把 head h 的 id 加上 offsets[h]，再去大表里查，等价于分别查 16 张小表。
        """
        # 广播相加: [B, L, 16] + [16] → [B, L, 16]
        shifted_input_ids = input_ids + self.offsets
        # 查表: [B, L, 16] → [B, L, 16, 64]
        output = self.embedding(shifted_input_ids)
        
        return output
    
# =====================================================================
# Engram：核心模块，将 n-gram 记忆以门控方式注入 Hyper-Connection 主干
# =====================================================================
class Engram(nn.Module):
    def __init__(self, layer_id):
        super().__init__()
        self.layer_id = layer_id
        # 1) 哈希映射器：input_ids → [B, L, 16] 多头哈希 id
        self.hash_mapping = NgramHashMapping(
            engram_vocab_size=engram_cfg.engram_vocab_size,
            max_ngram_size = engram_cfg.max_ngram_size,
            n_embed_per_ngram = engram_cfg.n_embed_per_ngram,
            n_head_per_ngram = engram_cfg.n_head_per_ngram,
            layer_ids = engram_cfg.layer_ids,
            tokenizer_name_or_path=engram_cfg.tokenizer_name_or_path,
            pad_id = engram_cfg.pad_id,
            seed = engram_cfg.seed,
        )
        # 2) 多头嵌入：[B, L, 16] → [B, L, 16, 64]
        #    list_of_N = 把该层的 [[8 个素数(n=2)], [8 个素数(n=3)]] 拍平成长度 16 的列表
        #    D = n_embed_per_ngram // n_head_per_ngram = 512 // 8 = 64
        self.multi_head_embedding = MultiHeadEmbedding(
            list_of_N = [x for y in self.hash_mapping.vocab_size_across_layers[self.layer_id] for x in y],
            D = engram_cfg.n_embed_per_ngram // engram_cfg.n_head_per_ngram,
        )
        # 3) ShortConv：对 [B, L, G, D] 做分组因果卷积
        #    dilation = max_ngram_size = 3，让卷积感受野覆盖一个 n-gram 窗口
        self.short_conv = ShortConv(
            hidden_size = backbone_config.hidden_size,      # 1024
            kernel_size = engram_cfg.kernel_size,           # 4
            dilation    = engram_cfg.max_ngram_size,        # 3
            hc_mult     = backbone_config.hc_mult,          # 4
        )
        # engram_hidden_size = (3-1) * 512 = 1024
        # 即 16 head × 64 维 拍平 = 1024，恰好等于 backbone hidden_size
        engram_hidden_size = (engram_cfg.max_ngram_size-1) * engram_cfg.n_embed_per_ngram
        # 4) Value 投影：把记忆嵌入统一投影到主干维度 → 作为"记忆值"
        self.value_proj = nn.Linear(engram_hidden_size,backbone_config.hidden_size)   # 1024 → 1024
        # 5) Key 投影：每个 hc 通道一个独立 Linear，生成"记忆键"
        #    用于和主干 query 做点积，算出门控 gate
        self.key_projs = nn.ModuleList(
            [nn.Linear(engram_hidden_size,backbone_config.hidden_size) for _ in range(backbone_config.hc_mult)]  # 4 个 1024→1024
        )
        # 6) 两组 RMSNorm：分别归一化 key 和 query，稳定点积
        self.norm1 = nn.ModuleList([nn.RMSNorm(backbone_config.hidden_size) for _ in range(backbone_config.hc_mult)])  # 4 个
        self.norm2 = nn.ModuleList([nn.RMSNorm(backbone_config.hidden_size) for _ in range(backbone_config.hc_mult)])  # 4 个
    
    def forward(self,hidden_states,input_ids):
        """
        ============ Engram 前向传播 ============
        输入:
            hidden_states: [B, L, HC_MULT, D] = [B, L, 4, 1024]   主干 Hyper-Connection 隐藏态
            input_ids:     [B, L]                                  原词表 token id
        输出:
            output:        [B, L, HC_MULT, D] = [B, L, 4, 1024]   注入记忆后的同形张量
        ========================================
        """

        # ---- 步骤 1: 计算 n-gram 多头哈希 id ----
        # hash_mapping.hash 返回字典 {layer_id: [B, L, 16] numpy}
        # 取当前层 → torch.from_numpy → hash_input_ids: [B, L, 16] long
        hash_input_ids = torch.from_numpy(self.hash_mapping.hash(input_ids)[self.layer_id])

        # ---- 步骤 2: 多头嵌入查表 + 拍平 ----
        # multi_head_embedding: [B, L, 16] → [B, L, 16, 64]
        # flatten(start_dim=-2): 把最后两维 (16, 64) 合并 → [B, L, 1024]
        # 即 engram_hidden_size = 16 * 64 = 1024
        embeddings = self.multi_head_embedding(hash_input_ids).flatten(start_dim=-2)   # [B, L, 1024]

        # ---- 步骤 3: 逐 hc 通道计算门控 gate ----
        # 思路: 用记忆 key 与主干 query 做点积 → 标量门控，控制记忆 value 的注入强度
        gates = []
        for hc_idx in range(backbone_config.hc_mult):   # hc_idx = 0,1,2,3
            # 3.1 记忆 key: Linear(1024→1024) → [B, L, 1024]
            key = self.key_projs[hc_idx](embeddings)
            # 3.2 RMSNorm 归一化 key
            normed_key = self.norm1[hc_idx](key)                          # [B, L, 1024]
            # 3.3 主干 query: 取该 hc 通道的隐藏态 → [B, L, 1024]
            query = hidden_states[:,:,hc_idx,:]                           # [B, L, 1024]
            # 3.4 RMSNorm 归一化 query
            normed_query = self.norm2[hc_idx](query)                      # [B, L, 1024]
            # 3.5 逐元素乘再求和 = 点积: [B, L, 1024] → [B, L]
            #     除以 sqrt(D)=sqrt(1024)=32 做缩放，防止数值过大
            gate = (normed_key * normed_query).sum(dim=-1) / math.sqrt(backbone_config.hidden_size)   # [B, L]
            # 3.6 "signed sqrt" 非线性: sign(gate) * sqrt(|gate|)
            #     作用: 压缩大值、放大小值，同时保留正负号；比直接 sigmoid 更具表达力
            gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()        # [B, L]
            # 3.7 sigmoid → (0,1) 区间的门控值
            gate = gate.sigmoid().unsqueeze(-1)                           # [B, L, 1]
            gates.append(gate)

        # gates: list of 4 个 [B, L, 1] → stack 到 dim=2 → [B, L, 4, 1] = [B, L, HC_MULT, 1]
        gates = torch.stack(gates,dim=2)

        # ---- 步骤 4: 用门控调制记忆 value ----
        # value_proj(embeddings): Linear(1024→1024) → [B, L, 1024]
        # unsqueeze(2): [B, L, 1024] → [B, L, 1, 1024]   在 hc 维上做广播
        # gates [B, L, 4, 1] * value [B, L, 1, 1024] → 广播 → [B, L, 4, 1024]
        # 即每个 hc 通道都被同一个 value 乘上不同的标量门控
        value = gates * self.value_proj(embeddings).unsqueeze(2)          # [B, L, 4, 1024]

        # ---- 步骤 5: ShortConv 局部时序平滑 + 残差 ----
        # short_conv(value): [B, L, 4, 1024] → [B, L, 4, 1024]
        #   内部: RMSNorm → 因果深度卷积(核4, dilation3, 感受野10) → SiLU
        # output = value + conv(value): 残差结构，让原始记忆信号与平滑后信号相加
        output = value + self.short_conv(value)                          # [B, L, 4, 1024]
        return output 

# =====================================================================
# TransformerBlock：挂载 Engram 的 Transformer 层（attn/moe 此处 mock 为恒等）
# =====================================================================
class TransformerBlock(nn.Module):
    def __init__(self,layer_id):
        super().__init__()
        self.attn = lambda x:x        # demo 中 mock 为恒等，实际应为 Attention
        self.moe  = lambda x:x        # demo 中 mock 为恒等，实际应为 MoE FFN
        self.engram = None
        if layer_id in engram_cfg.layer_ids:           # 仅在第 1、15 层挂载
            self.engram = Engram(layer_id=layer_id)
    
    def forward(self,input_ids,hidden_states):
        """
        输入:
            input_ids:     [B, L]
            hidden_states: [B, L, G, D] = [B, L, 4, 1024]
        输出:
            hidden_states: [B, L, G, D]
        三段残差结构: Engram → Attention → MoE
        """
        # 1) 若挂载了 Engram，则把记忆信号以残差方式注入主干
        if self.engram is not None:
            # engram 输出 [B, L, 4, 1024] + 主干 [B, L, 4, 1024] → [B, L, 4, 1024]
            hidden_states = self.engram(hidden_states=hidden_states,input_ids=input_ids) + hidden_states
        # 2) Attention 残差（此处 mock 为恒等）
        hidden_states = self.attn(hidden_states) + hidden_states
        # 3) MoE 残差（此处 mock 为恒等）
        hidden_states = self.moe(hidden_states) + hidden_states
        return hidden_states

# =====================================================================
# 主流程：拼装一个最小 LLM 并跑一次前向
# =====================================================================
if __name__ == '__main__':
    # LLM = [Embedding, 30 × TransformerBlock, LMHead Linear]
    LLM = [
        nn.Embedding(backbone_config.vocab_size,backbone_config.hidden_size),   # 129280 → 1024
        *[TransformerBlock(layer_id=layer_id) for layer_id in range(backbone_config.num_layers)],
        nn.Linear(backbone_config.hidden_size, backbone_config.vocab_size)     # 1024 → 129280
    ]

    text = "Only Alexander the Great could tame the horse Bucephalus."
    tokenizer = AutoTokenizer.from_pretrained(engram_cfg.tokenizer_name_or_path,trust_remote_code=True)
    # input_ids: [B=1, L]
    input_ids = tokenizer(text,return_tensors='pt').input_ids

    B,L = input_ids.shape

    for idx, layer in enumerate(LLM):
        if idx == 0:
            # ---- 第 0 层: Token Embedding ----
            # input_ids [B, L] → hidden_states [B, L, 1024]
            hidden_states = LLM[0](input_ids)
            ## mock hyper-connection: 把主干隐藏态复制 G=4 份，形成 [B, L, 4, 1024]
            # unsqueeze(2): [B, L, 1024] → [B, L, 1, 1024]
            # expand(-1, -1, 4, -1): → [B, L, 4, 1024]   （4 个 hc 通道初始化为同一份）
            hidden_states = hidden_states.unsqueeze(2).expand(-1, -1, backbone_config.hc_mult, -1)
        elif idx == len(LLM)-1:
            # ---- 最后一层: LM Head ----
            ## mock hyper-connection: 只取第 0 个 hc 通道作为输出
            # hidden_states [B, L, 4, 1024] → [B, L, 1024]
            hidden_states = hidden_states[:,:,0,:] 
            # Linear(1024 → 129280) → logits [B, L, 129280]
            output = layer(hidden_states)
        else:
            # ---- 中间层: TransformerBlock ----
            # 输入: input_ids [B, L], hidden_states [B, L, 4, 1024]
            # 输出: hidden_states [B, L, 4, 1024]
            hidden_states = layer(input_ids=input_ids,hidden_states=hidden_states)

    print("✅ Forward Complete!")
    print(f"{input_ids.shape=}\n{output.shape=}")
            
