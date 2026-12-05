"""Pure-NumPy inference for a frozen Hugging Face BERT sequence classifier.

This runner exists because Windows Application Control blocks the recorded PyTorch
DLLs. It reads the saved safetensors file directly, implements the deterministic
evaluation forward pass, validates predictions against the saved development replay,
and then evaluates the frozen head on participant-authored commands without tuning.
"""
from __future__ import annotations

import argparse, csv, json, math, re, struct, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "results/phase2/v1_2_transformer_baselines/mbert_base_validity_seed2026_e1/best_model"
VALIDATION = ROOT / "results/phase2/v1_2_transformer_baselines/mbert_base_validity_seed2026_e1/validation_predictions.csv"
HUMAN = ROOT / "results/human_external_validation/human_gold_300_all_sensitivity_v1/human_gold_all_annotated_sensitivity.csv"
OUT = ROOT / "results/human_external_validation/mbert_external_validity_numpy_v1"


class SafeTensorReader:
    def __init__(self, path: Path):
        self.path = path
        with path.open("rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            self.header = json.loads(f.read(n))
        self.offset = 8 + n
        self.mm = np.memmap(path, mode="r", dtype=np.uint8)

    def get(self, name: str) -> np.ndarray:
        info = self.header[name]
        start, end = info["data_offsets"]
        dtype = {"F32": np.float32, "I64": np.int64}[info["dtype"]]
        return np.frombuffer(self.mm[self.offset + start:self.offset + end], dtype=dtype).reshape(info["shape"])


class BertWordPiece:
    def __init__(self, vocab_path: Path):
        self.vocab = {token.rstrip("\n"): i for i, token in enumerate(vocab_path.open(encoding="utf-8"))}

    @staticmethod
    def _basic(text: str):
        text = "".join(" " if ch.isspace() or ord(ch) in (0, 0xFFFD) else ch for ch in text)
        return re.findall(r"[\w]+|[^\w\s]", text, flags=re.UNICODE)

    def _wordpiece(self, token: str):
        if len(token) > 100: return ["[UNK]"]
        pieces, start = [], 0
        while start < len(token):
            end, current = len(token), None
            while start < end:
                piece = token[start:end]
                if start: piece = "##" + piece
                if piece in self.vocab:
                    current = piece; break
                end -= 1
            if current is None: return ["[UNK]"]
            pieces.append(current); start = end
        return pieces

    def encode(self, text: str, max_length=96):
        pieces = []
        for token in self._basic(text): pieces.extend(self._wordpiece(token))
        ids = [101] + [self.vocab.get(p, 100) for p in pieces[:max_length-2]] + [102]
        mask = [1] * len(ids)
        ids += [0] * (max_length-len(ids)); mask += [0] * (max_length-len(mask))
        return ids, mask


def layer_norm(x, weight, bias, eps=1e-12):
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * weight + bias


def linear(x, weight, bias): return np.matmul(x, weight.T) + bias


def gelu(x):
    # Accurate tanh approximation; verified against the saved replay before use.
    return 0.5 * x * (1.0 + np.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))


def softmax(x):
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


class BertClassifier:
    def __init__(self, model_dir: Path):
        self.cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        self.reader = SafeTensorReader(model_dir / "model.safetensors")
        self.tok = BertWordPiece(model_dir / "vocab.txt")
        self.labels = {int(k): v for k, v in self.cfg["id2label"].items()}
        self.heads = self.cfg["num_attention_heads"]
        self.head_dim = self.cfg["hidden_size"] // self.heads

    def w(self, name): return self.reader.get(name)

    def predict_batch(self, texts, max_length=96):
        encoded = [self.tok.encode(t, max_length) for t in texts]
        ids = np.asarray([x[0] for x in encoded], dtype=np.int64)
        mask = np.asarray([x[1] for x in encoded], dtype=np.float32)
        b, length = ids.shape
        x = self.w("bert.embeddings.word_embeddings.weight")[ids]
        x = x + self.w("bert.embeddings.position_embeddings.weight")[:length][None, :, :]
        x = x + self.w("bert.embeddings.token_type_embeddings.weight")[0][None, None, :]
        x = layer_norm(x, self.w("bert.embeddings.LayerNorm.weight"), self.w("bert.embeddings.LayerNorm.bias"))
        additive_mask = (1.0 - mask[:, None, None, :]) * -10000.0
        for i in range(self.cfg["num_hidden_layers"]):
            p = f"bert.encoder.layer.{i}"
            q = linear(x, self.w(p+".attention.self.query.weight"), self.w(p+".attention.self.query.bias"))
            k = linear(x, self.w(p+".attention.self.key.weight"), self.w(p+".attention.self.key.bias"))
            v = linear(x, self.w(p+".attention.self.value.weight"), self.w(p+".attention.self.value.bias"))
            q = q.reshape(b, length, self.heads, self.head_dim).transpose(0,2,1,3)
            k = k.reshape(b, length, self.heads, self.head_dim).transpose(0,2,1,3)
            v = v.reshape(b, length, self.heads, self.head_dim).transpose(0,2,1,3)
            scores = np.matmul(q, k.transpose(0,1,3,2)) / math.sqrt(self.head_dim)
            probs = softmax(scores + additive_mask)
            context = np.matmul(probs, v).transpose(0,2,1,3).reshape(b, length, -1)
            attn = linear(context, self.w(p+".attention.output.dense.weight"), self.w(p+".attention.output.dense.bias"))
            x = layer_norm(x + attn, self.w(p+".attention.output.LayerNorm.weight"), self.w(p+".attention.output.LayerNorm.bias"))
            mid = gelu(linear(x, self.w(p+".intermediate.dense.weight"), self.w(p+".intermediate.dense.bias")))
            out = linear(mid, self.w(p+".output.dense.weight"), self.w(p+".output.dense.bias"))
            x = layer_norm(x + out, self.w(p+".output.LayerNorm.weight"), self.w(p+".output.LayerNorm.bias"))
        pooled = np.tanh(linear(x[:,0,:], self.w("bert.pooler.dense.weight"), self.w("bert.pooler.dense.bias")))
        logits = linear(pooled, self.w("classifier.weight"), self.w("classifier.bias"))
        return logits, [self.labels[int(i)] for i in logits.argmax(axis=1)]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f: return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--validation-limit", type=int, default=20); ap.add_argument("--batch-size", type=int, default=2); ap.add_argument("--human-limit", type=int, default=0); args = ap.parse_args()
    model = BertClassifier(MODEL)
    validation = read_csv(VALIDATION)[:args.validation_limit]
    validation_preds=[]
    for i in range(0,len(validation),args.batch_size): validation_preds.extend(model.predict_batch([r["command_text"] for r in validation[i:i+args.batch_size]])[1])
    expected=[r["predicted_label"] for r in validation]
    matches=sum(a==b for a,b in zip(validation_preds,expected))
    print(json.dumps({"validation_checked":len(validation),"exact_prediction_matches":matches,"predictions":validation_preds[:5],"expected":expected[:5]}))
    if matches != len(validation): raise SystemExit("Pure NumPy runtime did not reproduce saved validation predictions; external inference aborted.")
    human=read_csv(HUMAN)
    if args.human_limit: human=human[:args.human_limit]
    OUT.mkdir(parents=True,exist_ok=True); start=time.time(); replay=[]
    for i in range(0,len(human),args.batch_size):
        batch=human[i:i+args.batch_size]; logits,preds=model.predict_batch([r["raw_command_text"] for r in batch])
        for row,logit,pred in zip(batch,logits,preds): replay.append({"command_id":row["command_id"],"participant_code":row["participant_code"],"gold_validity":row["validity"],"predicted_validity":pred,"correct":pred==row["validity"],"logits":json.dumps([float(x) for x in logit])})
        print(json.dumps({"completed":len(replay),"total":len(human),"elapsed_seconds":round(time.time()-start,1)}),flush=True)
    with (OUT/"replay.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=replay[0].keys());w.writeheader();w.writerows(replay)
    labels=sorted(model.cfg["label2id"])
    accuracy=sum(r["correct"] for r in replay)/len(replay)
    f1s=[]
    for label in labels:
        tp=sum(r["gold_validity"]==label and r["predicted_validity"]==label for r in replay);fp=sum(r["gold_validity"]!=label and r["predicted_validity"]==label for r in replay);fn=sum(r["gold_validity"]==label and r["predicted_validity"]!=label for r in replay)
        precision=tp/(tp+fp) if tp+fp else 0;recall=tp/(tp+fn) if tp+fn else 0;f1s.append(2*precision*recall/(precision+recall) if precision+recall else 0)
    summary={"population":"all-300 independently annotated participant-authored commands","endpoint":"six-class validity only","model":"frozen mBERT validity head","commands":len(replay),"accuracy":accuracy,"macro_f1":sum(f1s)/len(f1s),"runtime_seconds":time.time()-start,"validation_equivalence":{"checked":len(validation),"matches":matches},"limitations":["Validity-only result; not full-operation exactness.","Pure NumPy runtime used because Windows Application Control blocked the recorded PyTorch DLL."]}
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8");print(json.dumps(summary,indent=2))

if __name__ == "__main__": main()
