"""Build train-only vocabulary/scaler, aligned tensors, optional GloVe matrix."""
import argparse, json, hashlib
from pathlib import Path
from collections import Counter
import numpy as np, pandas as pd, spacy, joblib
from sklearn.preprocessing import StandardScaler
from preprocessing_v2 import clean_text, MIN_WORDS, LABEL_MAP
from feature_extraction import FEATURE_NAMES, features_from_doc
S, W, MAX_VOCAB, MIN_FREQ = 48, 50, 40000, 2

def load_nlp():
    nlp=spacy.load('en_core_web_sm',disable=['parser','ner','lemmatizer'])
    nlp.add_pipe('sentencizer',first=True)
    return nlp

def sentence_tokens(doc):
    return [[t.text.lower() for t in sent if not t.is_space][:W] for sent in doc.sents][:S]

def encode(sentences,vocab):
    x=np.zeros((S,W),dtype=np.int32)
    for i,s in enumerate(sentences[:S]):
        ids=[vocab.get(t,1) for t in s[:W]]; x[i,:len(ids)]=ids
    return x

def prepare_one(raw_text,nlp,vocab,scaler):
    text=clean_text(raw_text)
    if len(text.split())<MIN_WORDS: raise ValueError('Article must have at least 50 words after cleaning.')
    doc=nlp(text); x=encode(sentence_tokens(doc),vocab)
    f=scaler.transform(np.array([features_from_doc(doc)],dtype=np.float32)).astype(np.float32)
    return x[None,:,:],f

def glove_matrix(path,vocab):
    rng=np.random.default_rng(42); matrix=rng.normal(0,.05,(len(vocab),100)).astype(np.float32); matrix[0]=0; found=0
    with open(path,encoding='utf8') as f:
        for line in f:
            parts=line.rstrip().split(); idx=vocab.get(parts[0]) if parts else None
            if idx is not None and idx>=2 and len(parts)==101:
                matrix[idx]=np.asarray(parts[1:],dtype=np.float32); found+=1
    print('GloVe coverage:',found,'/',len(vocab)-2)
    return matrix

def build(data_dir,artifact_dir,tensor_dir,glove=None):
    data_dir,artifact_dir,tensor_dir=map(Path,(data_dir,artifact_dir,tensor_dir)); artifact_dir.mkdir(parents=True,exist_ok=True); tensor_dir.mkdir(parents=True,exist_ok=True)
    nlp=load_nlp(); parts={k:pd.read_csv(data_dir/f'{k}.csv') for k in ('train','val','test')}
    counts=Counter()
    # Only training text enters vocabulary; disable tagging for first pass.
    with nlp.select_pipes(enable=['sentencizer']):
        for doc in nlp.pipe(parts['train'].text,batch_size=64):
            for sentence in sentence_tokens(doc): counts.update(sentence)
    vocab={'<PAD>':0,'<UNK>':1}
    for token,count in sorted(counts.items(),key=lambda x:(-x[1],x[0])):
        if count<MIN_FREQ or len(vocab)>=MAX_VOCAB: break
        if token not in vocab: vocab[token]=len(vocab)
    (artifact_dir/'vocab.json').write_text(json.dumps(vocab,ensure_ascii=False))
    (artifact_dir/'feature_names.json').write_text(json.dumps(FEATURE_NAMES,indent=2))
    config={'preprocessing_version':'V2','max_sents':S,'max_words':W,'vocab_size':len(vocab),'pad_idx':0,'unk_idx':1,'embedding_dim':100,'feature_dim':13,'label_map':LABEL_MAP,'input':'body_only','min_words':MIN_WORDS,'features_scope':'full_clean_body','spacy_version':spacy.__version__,'spacy_model_version':nlp.meta.get('version'),'feature_names':FEATURE_NAMES}
    (artifact_dir/'config.json').write_text(json.dumps(config,indent=2))
    scaler=StandardScaler()
    for name,part in parts.items():
        n=len(part); x=np.zeros((n,S,W),dtype=np.int32); f=np.zeros((n,13),dtype=np.float32)
        for i,doc in enumerate(nlp.pipe(part.text,batch_size=32)):
            x[i]=encode(sentence_tokens(doc),vocab); f[i]=features_from_doc(doc)
            if (i+1)%1000==0: print(name,i+1,'/',n,flush=True)
        assert np.isfinite(f).all()
        if name=='train': scaler.fit(f); joblib.dump(scaler,artifact_dir/'scaler.joblib')
        scaled=scaler.transform(f).astype(np.float32)
        np.save(tensor_dir/f'X_{name}.npy',x); np.save(tensor_dir/f'F_{name}.npy',scaled); np.save(tensor_dir/f'y_{name}.npy',part.label.to_numpy(dtype=np.int64)); np.save(tensor_dir/f'ids_{name}.npy',part.article_id.to_numpy(dtype=np.int64))
        print(name,x.shape,scaled.shape)
    if glove: np.save(artifact_dir/'embedding_matrix.npy',glove_matrix(glove,vocab))
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data',default='data/processed_v2'); p.add_argument('--artifacts',default='artifacts_v2'); p.add_argument('--tensors',default='tensors_v2'); p.add_argument('--glove'); a=p.parse_args(); build(a.data,a.artifacts,a.tensors,a.glove)
