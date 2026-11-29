"""X1: reservoir of replaceable vocabulary IDs (padding rows + under-trained candidates + never-used-in-code), Qwen3.5-4B and DeepSeek-V4-Flash-0731."""
import json, numpy as np, collections, sys
from pathlib import Path
from tokenizers import Tokenizer
import os
R=str(Path(__file__).resolve().parents[2])+'/'
# raw inputs (tokenizer.json copies, bf16 matrices from rangefetch.py) live in WSP_HANDOFF_DIR (default: runs/handoff_x1/raw)
os.chdir(os.environ.get('WSP_HANDOFF_DIR', R+'runs/handoff_x1/raw'))
def load(fn):
    m=json.load(open(fn+'.json')); a=np.memmap(fn,dtype=np.uint16,mode='r',shape=tuple(m['shape'])); return a
def rows_f32(a,i0,i1): return (a[i0:i1].astype(np.uint32)<<16).view(np.float32)
def norms_and_cos(a, ref):
    N=a.shape[0]; nr=np.empty(N,np.float32); cs=np.empty(N,np.float32); refn=ref/np.linalg.norm(ref)
    for i in range(0,N,16384):
        x=rows_f32(a,i,min(N,i+16384)); n=np.linalg.norm(x,axis=1); nr[i:i+len(x)]=n; cs[i:i+len(x)]=(x@refn)/np.maximum(n,1e-12)
    return nr,cs
texts=[json.loads(l)['text'] for l in open(R+'data/code_aux.jsonl')]+[json.loads(l)['text'] for l in open(R+'data/code_aux_stdlib.jsonl')]
outs=[]
for s in ['m0_select','m0_dev_edit']:
    outs+=[json.loads(l)['text'] for l in open(R+f'runs/{s}/outputs.jsonl')]
res={}
for name,tokf,embs in [('qwen3.5-4b','qwen_tok.json',['qwen_embed.bin']),('deepseek-v4-flash-0731','ds_tok.json',['ds_embed.bin','ds_head.bin'])]:
    tok=Tokenizer.from_file(tokf); Vt=tok.get_vocab_size(with_added_tokens=True)
    added={t.content for t in tok.get_added_tokens_decoder().values()} if hasattr(tok,'get_added_tokens_decoder') else set()
    ids_added=set(tok.get_added_tokens_decoder().keys())
    A=[load(e) for e in embs]; Vm=A[0].shape[0]
    r={'tokenizer_size':Vt,'matrix_rows':Vm,'padding_rows':Vm-Vt,'tied':len(A)==1,'n_added_special':len(ids_added)}
    # code frequency
    cnt=collections.Counter()
    for t in texts+outs: cnt.update(tok.encode(t,add_special_tokens=False).ids)
    ntok=sum(cnt.values()); r['code_corpus_tokens']=ntok; r['code_bytes_per_token']=sum(len(t.encode()) for t in texts+outs)/ntok
    used=np.zeros(Vm,bool); used[list(cnt.keys())]=True
    r['ids_used_in_code_corpus']=int(used.sum()); r['ids_never_used_in_code_corpus']=int(Vt-used[:Vt].sum())
    cnt_out=collections.Counter()
    for t in outs: cnt_out.update(tok.encode(t,add_special_tokens=False).ids)
    r['ids_used_in_m0_outputs']=len(cnt_out)
    for k,a in zip(['in' if len(A)>1 else 'tied','out' if len(A)>1 else None],A):
        if k is None: continue
        pad=rows_f32(a,Vt,Vm) if Vm>Vt else None
        if pad is not None:
            pn=np.linalg.norm(pad,axis=1); r[f'{k}_pad_norm_mean']=float(pn.mean()); r[f'{k}_pad_norm_max']=float(pn.max())
            r[f'{k}_pad_rows_identical']=bool(np.allclose(pad,pad[0]))
        ref = pad.mean(0) if (pad is not None and np.linalg.norm(pad.mean(0))>1e-6) else None
        allm = np.zeros(a.shape[1],np.float32)
        for i in range(0,Vt,16384): allm+=rows_f32(a,i,min(Vt,i+16384)).sum(0)
        allm/=Vt
        nr,cs=norms_and_cos(a, ref if ref is not None else allm)
        r[f'{k}_reference']='mean_of_padding_rows' if ref is not None else 'global_mean_row'
        r[f'{k}_norm_quantiles_real']=[float(x) for x in np.quantile(nr[:Vt],[0,.01,.05,.5,.95,1])]
        np.save(f'{name}_{k}_norm.npy',nr); np.save(f'{name}_{k}_cos.npy',cs)
        # Magikarp-style candidate set: top 2% by similarity to unused reference (tied/out) or lowest input norm (untied in)
        real=np.arange(Vt); mask=np.array([i not in ids_added for i in real])
        score = cs[:Vt] if (k!='in') else -nr[:Vt]
        top=np.argsort(-score[mask])[:int(0.02*mask.sum())]; cand=real[mask][top]
        r[f'{k}_magikarp_top2pct']=len(cand)
        r[f'{k}_top2pct_never_in_code']=int((~used[cand]).sum())
        r[f'{k}_top2pct_examples']=[tok.id_to_token(int(i)) for i in cand[:25]]
    res[name]=r
json.dump(res,open('x1_reservoir.json','w'),indent=1,ensure_ascii=False); print(json.dumps(res,indent=1,ensure_ascii=False))
