"""
第十三课练习：mini 数据清洗管线
================================
构造带噪声的模拟语料 → 清洗（HTML 剥离/URL/广告）→ 过滤（长度/语言占比）→ 去重 → 统计对比
运行：python data_clean.py   （纯 Python，无依赖）
"""
import re
import hashlib

# ---------- 1. 构造带噪声的「原始爬取结果」----------
raw_docs = [
    "<html><body><p>机器学习是人工智能的核心。</p></body></html>",
    "机器学习是人工智能的核心。",                        # 与上一条重复
    "深度学习是机器学习的一个分支，使用多层神经网络。",
    "   ",                                              # 空白文档
    "h",                                                # 过短
    "http://example.com 广告 点击领取大奖！！！",          # URL + 广告噪声
    "床前明月光，疑是地上霜。举头望明月，低头思故乡。",
    "床前明月光，疑是地上霜。举头望明月，低头思故乡。",    # 重复
    "深度学习是机器学习的一个分支，使用多层神经网络。",    # 重复
    "今天天气真不错我们出去走走吧",                        # 无标点短句（示意：真实管线还会过滤这类）
    "asdfghjkl qwertyuiop zxcvbnm",                     # 无意义字符
    "Python 是一种编程语言，常用于数据科学。",
]
print(f"原始文档数: {len(raw_docs)}")

# ---------- 2. 基础清洗 ----------
def strip_html(text):
    return re.sub(r"<[^>]+>", " ", text)

def clean_text(text):
    text = strip_html(text)
    text = re.sub(r"http\S+", "", text)            # 去 URL
    text = re.sub(r"\s+", " ", text).strip()        # 合并空白
    return text

cleaned = [clean_text(t) for t in raw_docs]

# ---------- 3. 质量过滤 ----------
def is_chinese_ratio_ok(text, min_ratio=0.5):
    cjk = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
    return cjk / max(len(text), 1) >= min_ratio

def quality_filter(doc):
    if len(doc) < 10:
        return False                       # 过短
    if not is_chinese_ratio_ok(doc):
        return False                       # 中文字符占比过低（乱码/外语/无意义）
    if "广告" in doc or "大奖" in doc:
        return False                       # 广告噪声（示意）
    return True

passed = [d for d in cleaned if quality_filter(d)]

# ---------- 4. 精确去重 ----------
seen, deduped = set(), []
for d in passed:
    h = hashlib.md5(d.encode()).hexdigest()
    if h not in seen:
        seen.add(h)
        deduped.append(d)

# ---------- 5. 统计对比 ----------
def stats(name, docs):
    total = sum(len(d) for d in docs)
    print(f"{name:<10} 文档数={len(docs):>3}  总字数={total:>5}  平均长度={total/max(len(docs),1):.1f}")

print("\n=== 清洗前后对比 ===")
stats("原始", raw_docs)
stats("清洗后", deduped)

print("\n最终语料：")
for d in deduped:
    print("  -", d)

print("""
观察：
  1) 12 条 → 几条？被删的每一条是因为哪条规则？
  2) 真实管线里还有模糊去重(MinHash)、PPL 过滤、安全过滤等，这里只演示核心机制。
""")
