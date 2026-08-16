"""
第九课练习：纯 Python 手写 BPE（Byte Pair Encoding）
=====================================================
目标：观察「词表是怎么一步步合并出来的」，并验证编码/解码闭环。
运行：python bpe_from_scratch.py   （无任何第三方依赖）
"""
from collections import Counter

# 语料（可换成任意文本体验）
corpus = "low lower lowest newest wider widerest".split()

# ---------- 核心函数 ----------
def get_stats(ids):
    """统计所有相邻 token 对的频率（相邻 = (ids[i], ids[i+1])）"""
    return Counter(zip(ids, ids[1:]))

def merge(ids, pair, new_id):
    """把 ids 中所有相邻的 pair 合并成 new_id"""
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out

def tok_repr(i):
    """id -> 可读字符串（<256 是字符码点，>=256 是合并出的子词）"""
    return chr(i) if i < 256 else f"[{i}]"

# ---------- 1. 初始化：字符级 ----------
all_ids = [ord(c) for w in corpus for c in w]
print("初始 token 序列:", [tok_repr(i) for i in all_ids])

# ---------- 2. 训练：合并 num_merges 次 ----------
num_merges = 8
next_id = 256            # 0-255 留给字符，新子词从 256 开始
merges = {}              # (a, b) -> new_id，按训练顺序记录

print(f"\n开始 {num_merges} 次合并：")
for m in range(num_merges):
    pairs = get_stats(all_ids)
    if not pairs:
        break
    (a, b), freq = max(pairs.items(), key=lambda x: x[1])
    merges[(a, b)] = next_id
    print(f"merge #{m+1}: {tok_repr(a)}{tok_repr(b)} -> id {next_id}  (频率 {freq})")
    all_ids = merge(all_ids, (a, b), next_id)
    next_id += 1

print(f"\n最终词表大小: {next_id}")
print("合并规则:", {f"{tok_repr(a)}{tok_repr(b)}": i for (a, b), i in merges.items()})

# ---------- 3. 编码 / 解码闭环验证 ----------
def encode(text):
    ids = [ord(c) for c in text]
    for (a, b), new in merges.items():      # 按训练顺序应用 merge
        ids = merge(ids, (a, b), new)
    return ids

def decode(ids):
    def expand(i):
        if i < 256:
            return chr(i)
        for (a, b), new in merges.items():
            if new == i:
                return expand(a) + expand(b)
        raise ValueError(i)
    return "".join(expand(i) for i in ids)

for test in ["lowest", "wider", "low wider newest"]:
    enc = encode(test)
    dec = decode(enc)
    print(f"encode('{test}') = {enc}  ->  decode = '{dec}'  (还原{'OK' if dec == test else 'FAIL'})")

print("""
观察：
  1) 前几次合并的都是高频片段（如 lo/low），体现「常用词优先整词化」。
  2) 语料里没出现过的词（OOV）也能被编码——拆成见过的子词片段。
  3) 这就是 GPT 词表的工作方式：common words 整词 + rare words 片段。
""")
