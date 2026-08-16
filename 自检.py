# 自检.py —— 环境就绪后跑一遍，确认全部练习脚本可用
# ======================================================
# 运行: python 自检.py   （在仓库根目录）
# 作用: ① 语法检查全部 .py 脚本  ② 运行 numpy 类核心脚本冒烟测试
# 全 ✅ = 课程代码全部就绪，开始 L1！
import os
import subprocess
import sys
import py_compile

ROOT = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(ROOT, "code")

print("=== [1/2] 语法检查全部 .py 脚本 ===")
py_files = []
for root, _, files in os.walk(CODE):
    for f in sorted(files):
        if f.endswith(".py"):
            py_files.append(os.path.join(root, f))

errors = []
for f in py_files:
    try:
        py_compile.compile(f, doraise=True)
        print(f"  OK  {os.path.relpath(f, ROOT)}")
    except py_compile.PyCompileError as e:
        errors.append(f)
        print(f"  ❌ 语法错误 {os.path.relpath(f, ROOT)}: {e}")

print(f"\n共 {len(py_files)} 个脚本，语法错误 {len(errors)} 个")

print("\n=== [2/2] 运行 numpy 类核心脚本（冒烟测试）===")
numpy_only = [
    "lesson01/linear_regression_numpy.py",   # L1 线性回归
    "lesson01/mlp_xor_numpy.py",             # L1 XOR
    "lesson04/word2vec_numpy.py",            # L4 word2vec（约 30 秒）
    "lesson06/attention_from_scratch.py",    # L6 Attention
    "lesson08/rope_demo.py",                 # L8 RoPE
    "lesson09/bpe_from_scratch.py",          # L9 BPE
    "lesson23/quantize_demo.py",             # L23 量化误差
]
for rel in numpy_only:
    p = os.path.join(CODE, rel.replace("/", os.sep))
    try:
        r = subprocess.run([sys.executable, p], capture_output=True, text=True,
                           timeout=600, cwd=os.path.dirname(p))
        if r.returncode == 0:
            print(f"  [OK] {rel}  (运行成功)")
        else:
            tail = (r.stderr.strip().splitlines() or ["?"])[-1]
            print(f"  [FAIL] {rel}  (exit={r.returncode})\n     最后报错: {tail}")
    except Exception as e:
        print(f"  [WARN] {rel} 运行异常: {e}")

print("\n=== 完成 ===")
print("全部 OK = 课程代码就绪，开始 L1！（torch 类脚本在 L2+ 用到时逐个跑）")
