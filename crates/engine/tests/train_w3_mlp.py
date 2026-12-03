"""离线训练通用结构特征的 pairwise 残差头；输入为测试探针的训练分段 JSON。"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

SEED = 381
rng = np.random.default_rng(SEED)
data = json.loads(Path(sys.argv[1]).read_text())
if isinstance(data, dict) and 'pairs' in data:
    xs, ys, validation = zip(*data['pairs'])
else:
    training = next(c for c in data if c['name'] == 'w3-train.json')
    xs, ys, validation = [], [], []
    for case in training['cases']:
        rows = [r for r in case['candidates'] if r.get('features')]
        positive = next((r for r in rows if r['word'] == case['expected']), None)
        if positive is None:
            continue
        for negative in rows[:12]:
            if negative is positive or len(negative['word']) != len(positive['word']):
                continue
            xs.append(positive['features'])
            ys.append(negative['features'])
            # 同一原始消息的干净读音和所有漏键版本保持在同一分区。
            group = case['id'].split('-omit')[0][:-1]
            validation.append(int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % 5 == 0)
x, y = np.array(xs) / 16, np.array(ys) / 16
valid = np.array(validation)
w = rng.normal(0, .08, (16, 16))
b = np.full(16, .3)
v = np.abs(rng.normal(0, .08, 16))
w[:, 0] = 0
w[:, [4, 5, 6, 7, 11, 13]] = np.abs(w[:, [4, 5, 6, 7, 11, 13]])
c = np.zeros(1)
params = [w, b, v, c]
moments = [np.zeros_like(p) for p in params]
variances = [np.zeros_like(p) for p in params]
best = float('inf')
for step in range(1, 501):
    a, d = np.maximum(x @ w.T + b, 0), np.maximum(y @ w.T + b, 0)
    delta = np.clip(x[:, 0] - y[:, 0] + (a - d) @ v, -30, 30)
    loss = np.logaddexp(0, -delta)
    val = loss[valid].mean()
    if val < best:
        best = val
        saved = [p.copy() for p in params]
    g = -1 / (1 + np.exp(delta))
    g[valid] = 0
    g /= (~valid).sum()
    ga = g[:, None] * v * (a > 0)
    gd = -g[:, None] * v * (d > 0)
    grads = [ga.T @ x + gd.T @ y, (ga + gd).sum(0), (g[:, None] * (a - d)).sum(0), np.zeros(1)]
    for p, grad, m, variance in zip(params, grads, moments, variances):
        grad += .01 * p
        m[:] = .9 * m + .1 * grad
        variance[:] = .999 * variance + .001 * grad * grad
        p -= .005 * (m / (1 - .9**step)) / (np.sqrt(variance / (1 - .999**step)) + 1e-8)
    w[:, 0] = 0
    w[:, [4, 5, 6, 7, 11, 13]] = np.maximum(w[:, [4, 5, 6, 7, 11, 13]], 0)
    v[:] = np.maximum(v, 0)
w, b, v, c = saved
qw = np.rint(w * 64).clip(-127, 127).astype(int)
qb = np.rint(b * 1024).astype(int)
qv = np.rint(v * 64).clip(-127, 127).astype(int)

def score(f):
    h = np.clip(np.trunc((f @ qw.T + qb) / 64), 0, 1024)
    return f[:, 0] / 16 + np.clip(np.trunc((h @ qv) / 64), -64, 64) / 16

print(json.dumps({'seed': SEED, 'pairs': len(x), 'validation_pairs': int(valid.sum()),
                  'validation_loss': best, 'quantized_pair_accuracy': float((score(x*16) > score(y*16))[valid].mean()),
                  'input_sha256': hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest()}, indent=2))
source = 'static WEIGHTS: Weights = Weights {\n    input: [\n'
source += ''.join('        ' + str(row.tolist()) + ',\n' for row in qw)
source += '    ],\n    bias: ' + str(qb.tolist()) + ',\n    output: ' + str(qv.tolist()) + ',\n    output_bias: 0,\n};'
Path(sys.argv[2]).write_text(source + '\n')
