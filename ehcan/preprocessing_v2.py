"""WELFake V2: deterministic boilerplate cleaning + approximate near-duplicate groups.
Keeps V1 split membership; quarantines lower-priority members of cross-split groups.
Run from the existing project's root, next to preprocessing.py.
"""
import argparse, json, re, html, unicodedata, hashlib
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from preprocessing import clean_text as clean_v1, canonical, digest, MIN_WORDS, LABEL_MAP

# Narrow patterns observed in V1 training text / common publisher navigation.
# Apply to all classes, never use a label to choose cleaning rules.
PHRASES = [
 r'No profanity, racial slurs, direct threats, or threatening language\.',
 r'No product advertisements\.',
 r'Please post comments in English\.',
 r'Please keep your comments on topic with the article\.(?:\s*If you wish to comment on another subject, you may search for a relevant article and join or start a discussion there\.)?',
 r'We encourage you to share and republish our reports, analyses, breaking news and videos\s*\(\s*Click for details\s*\)\.?',
 r'Join our newsletter to receive exclusive updates, interviews, discounts, and more\.\s*Join Us!',
 r'You must be logged in to post a comment\s*(?:Login\s*)?(?:WHAT[’\']S HOT)?',
 r'You can follow her on Twitter here and Facebook here\.?',
 r'Please like and share this story on Facebook or Twitter\.?',
 r'This material may not be published, broadcast, rewritten, or redistributed\.\s*(?:However, linking directly to the articles is permitted and encouraged\.)?',
]
PHRASE_RE = re.compile('|'.join('(?:'+x+')' for x in PHRASES), re.I)
LINE_RE = re.compile(r'''(?:follow us on (?:twitter|facebook|instagram)[!.]?|for entire article click link|stay updated via email newsletter:?\s*(?:related)?|privacy policy|source add to the conversation using facebook comments|delivered by the daily sheeple|give your spam filter something to do\.\s*daily headlines|(?:featured image|image credit|photo credit|image source|photo source)\s*[:\-–].{0,250}|the associated press contributed to this report\.?|all rights reserved\.?)''', re.I)
TAIL_RE = re.compile(r'''(?:\b(?:follow us on (?:twitter|facebook|instagram)[!.]?|for entire article click link|stay updated via email newsletter:?\s*(?:related)?|source add to the conversation using facebook comments|delivered by the daily sheeple|the associated press contributed to this report\.?|privacy policy|all rights reserved\.?|about author)\s*|\b(?:image credit|photo credit|featured image|image source|photo source)\s*[:\-–]\s*[^.!?]{0,160}[.!?]?)\s*$''',re.I)

def clean_text(text):
    """Same raw-input function for dataset preparation and prediction."""
    if not isinstance(text,str): return ''
    s=unicodedata.normalize('NFKC',html.unescape(text)).replace('\r\n','\n').replace('\r','\n')
    # Preserve paragraph boundaries until line-based cleaning is finished.
    s=re.sub(r'<br\s*/?>|</(?:p|div|li)>','\n',s,flags=re.I)
    s='\n'.join(line for line in s.splitlines() if not LINE_RE.fullmatch(line.strip()))
    s=clean_v1(s)
    s=PHRASE_RE.sub(' ',s)
    while True:
        new=TAIL_RE.sub('',s).strip()
        if new==s: break
        s=new
    return ' '.join(s.split())

class DSU:
    def __init__(self,n): self.parent=list(range(n)); self.size=[1]*n
    def root(self,i):
        while self.parent[i]!=i:
            self.parent[i]=self.parent[self.parent[i]]; i=self.parent[i]
        return i
    def union(self,i,j):
        i,j=self.root(i),self.root(j)
        if i==j:return False
        if self.size[i]<self.size[j]:i,j=j,i
        self.parent[j]=i; self.size[i]+=self.size[j];return True

# 64-bit deterministic hashes of consecutive five-word sequences. MinHash uses
# the low 32 bits for candidate generation; verification uses 64-bit shingles.
TOKEN_RE=re.compile(r'\w+')
@lru_cache(maxsize=150000)
def token_hash(token): return int.from_bytes(hashlib.blake2b(token.encode('utf8'),digest_size=8).digest(),'little')

def shingles(text):
    words=TOKEN_RE.findall(text.casefold())
    if len(words)<5:return np.empty(0,dtype=np.uint64)
    t=np.fromiter((token_hash(w) for w in words),dtype=np.uint64,count=len(words))
    h=t[:-4].copy()
    for k in range(1,5): h=h*np.uint64(1000003)+t[k:k+len(h)]
    return np.unique(h)

BANDS, ROWS=16,6

def signature(s,a,b):
    if not len(s):return np.full(len(a),np.iinfo(np.uint64).max,dtype=np.uint64)
    x=s & np.uint64(0xffffffff)
    result=np.full(len(a),np.iinfo(np.uint64).max,dtype=np.uint64)
    for start in range(0,len(x),2048):
        v=(x[start:start+2048,None]*a+b) % np.uint64(4294967311)
        result=np.minimum(result,v.min(axis=0))
    return result

def near_groups(texts,threshold=.8,progress=True):
    """LSH candidate generation, exact Jaccard on hashed shingle sets.
    Returns connected components and a spanning forest of verified edges.
    Approximate candidate recall: absence of detected overlap is not proof of none.
    """
    n=len(texts); rng=np.random.default_rng(42)
    a=rng.integers(1,2**31,size=BANDS*ROWS,dtype=np.uint64)
    b=rng.integers(0,2**31,size=BANDS*ROWS,dtype=np.uint64)
    sets=[]; sig=np.empty((n,BANDS*ROWS),dtype=np.uint64)
    for i,t in enumerate(texts):
        s=shingles(t);sets.append(s);sig[i]=signature(s,a,b)
        if progress and (i+1)%5000==0:print('Shingled',i+1,'/',n,flush=True)
    d=DSU(n); failed=set(); edges=[]; checks=0
    for band in range(BANDS):
        buckets=defaultdict(list)
        for i in range(n):
            if len(sets[i]):buckets[sig[i,band*ROWS:(band+1)*ROWS].tobytes()].append(i)
        for ids in buckets.values():
            if len(ids)<2:continue
            for i,j in combinations(ids,2):
                if d.root(i)==d.root(j):continue
                si,sj=sets[i],sets[j]; ni,nj=len(si),len(sj)
                if min(ni,nj)<threshold*max(ni,nj):continue
                pair=(i,j)
                if pair in failed:continue
                checks+=1
                overlap=len(np.intersect1d(si,sj,assume_unique=True)); score=overlap/(ni+nj-overlap)
                if score>=threshold:
                    d.union(i,j);edges.append((i,j,score))
                else:
                    # Bound cache memory; evicting merely causes extra verification.
                    if len(failed)>=500000:failed.clear()
                    failed.add(pair)
        if progress:print(f'LSH band {band+1}/{BANDS}: {len(edges)} verified linking edges, {checks} comparisons',flush=True)
    return d,edges,checks

def counts(df):return {'rows':len(df),'labels':{str(k):int(v) for k,v in df.label.value_counts().sort_index().items()}}

def prepare(raw_path,v1_path,out,threshold=.8):
    v1_path=Path(v1_path);out=Path(out)
    if out.resolve()==v1_path.resolve():raise ValueError('V2 output must differ from V1 directory')
    if any((out/f'{s}.csv').exists() for s in ('train','val','test')):raise ValueError('Output already contains CSVs; choose a new directory to avoid mixing versions.')
    out.mkdir(parents=True,exist_ok=True)
    parts=[]
    for s in ('train','val','test'):
        p=pd.read_csv(v1_path/f'{s}.csv',usecols=['article_id','label','group_id','text']);p['split_v1']=s;parts.append(p)
    old=pd.concat(parts,ignore_index=True);del parts
    if not old.article_id.is_unique or not set(old.label)=={0,1}:raise ValueError('Invalid V1 IDs or labels')
    if old.groupby('group_id').split_v1.nunique().max()!=1:raise ValueError('V1 title groups overlap')
    old=old.rename(columns={'text':'text_v1','group_id':'group_v1','label':'label_v1'})
    raw=pd.read_csv(raw_path,usecols=['Unnamed: 0','title','text','label']).rename(columns={'Unnamed: 0':'article_id'})
    df=old.merge(raw,on='article_id',how='left',validate='one_to_one');del raw,old
    if not df.label.eq(df.label_v1).all():raise ValueError('V1/raw ID-label mismatch')
    df=df.drop(columns='label_v1').sort_values('article_id').reset_index(drop=True)
    report={'version':'V2','v1_input':counts(df),'jaccard_threshold':threshold,'shingle_words':5,'minhash_permutations':BANDS*ROWS,'lsh_bands':BANDS,'lsh_rows':ROWS,'split_policy':'preserve V1 memberships; quarantine train before val before test'}
    print('Cleaning original raw bodies for V1 article IDs',flush=True)
    df['text']=df.text.map(clean_text);df['title']=df.title.map(clean_text)
    df['n_words']=df.text.map(lambda t:len(t.split()))
    report['changed_bodies_vs_v1']=counts(df[df.text!=df.text_v1]);df=df.drop(columns='text_v1')
    quarantine=[]
    def drop(mask,reason):
        nonlocal df
        bad=df.loc[mask,['article_id','label','split_v1']].copy();bad['reason']=reason;quarantine.append(bad)
        report[reason]=counts(df[mask]);df=df[~mask].reset_index(drop=True)
    drop(df.n_words<MIN_WORDS,'below_min_words')
    df['body_hash']=df.text.map(digest);df['title_hash']=df.title.map(lambda t:digest(t) if canonical(t) else '')
    conflicts=df.groupby('body_hash').label.nunique();bad=conflicts[conflicts>1].index
    drop(df.body_hash.isin(bad),'conflicting_exact_bodies')
    # Retain all exact copies temporarily so their title/split connections are not lost.
    near,edges,checks=near_groups(df.text.tolist(),threshold)
    nr=[near.root(i) for i in range(len(df))];sizes=Counter(nr)
    df['near_group_id']=[f'near:{int(df.article_id.iloc[r])}' for r in nr]
    report['near_duplicate_components']=sum(v>1 for v in sizes.values());report['articles_in_near_components']=sum(v for v in sizes.values() if v>1)
    report['verified_linking_edges']=len(edges);report['candidate_jaccard_checks']=checks
    report['mixed_label_near_components']=int((df.groupby('near_group_id').label.nunique()>1).sum())
    pd.DataFrame([(int(df.article_id.iloc[i]),int(df.article_id.iloc[j]),round(score,6),df.split_v1.iloc[i],df.split_v1.iloc[j]) for i,j,score in edges],columns=['article_id_a','article_id_b','jaccard','split_a','split_b']).to_csv(out/'near_duplicate_edges.csv',index=False)
    groups=DSU(len(df));seen={}
    for i,row in enumerate(df[['group_v1','title_hash','body_hash','near_group_id']].itertuples(index=False,name=None)):
        for kind,key in enumerate(row):
            if not key:continue
            k=(kind,key)
            if k in seen:groups.union(i,seen[k])
            else:seen[k]=i
    df['group_id']=[f'v2:{int(df.article_id.iloc[groups.root(i)])}' for i in range(len(df))]
    report['cross_split_components_before_quarantine']=int((df.groupby('group_id').split_v1.nunique()>1).sum())
    priority={'train':0,'val':1,'test':2}; rank=df.split_v1.map(priority)
    drop(rank<rank.groupby(df.group_id).transform('max'),'cross_split_quarantine')
    drop(df.duplicated('body_hash',keep='first'),'same_label_exact_duplicates')
    assert df.article_id.is_unique and df.body_hash.is_unique
    assert df.groupby('group_id').split_v1.nunique().max()==1
    assert df.groupby('near_group_id').split_v1.nunique().max()==1
    cols=['article_id','title','text','label','n_words','body_hash','group_id','near_group_id']
    report['splits']={}
    for s in ('train','val','test'):
        p=df[df.split_v1==s];assert set(p.label)=={0,1};p[cols].to_csv(out/f'{s}.csv',index=False);report['splits'][s]=counts(p)
    report['cleaned_rows']=len(df)
    report['remaining_markers_body']={name:{str(k):int(v) for k,v in df.text.str.contains(p,case=False,regex=True).groupby(df.label).sum().items()} for name,p in {'Reuters_any':r'\bReuters\b','credit_phrases':r'\b(?:featured image|image credit|photo credit)\b','video_marker':r'\[\s*VIDEO\s*\]','url':r'https?://'}.items()}
    pd.concat(quarantine,ignore_index=True).to_csv(out/'removed_articles.csv',index=False)
    (out/'audit_v2.json').write_text(json.dumps(report,indent=2),encoding='utf8');print(json.dumps(report,indent=2));return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--csv',required=True);p.add_argument('--v1',default='data/processed');p.add_argument('--out',default='data/processed_v2');p.add_argument('--threshold',type=float,default=.8);a=p.parse_args()
    if not .5<=a.threshold<=1:p.error('threshold must be between .5 and 1')
    prepare(a.csv,a.v1,a.out,a.threshold)
