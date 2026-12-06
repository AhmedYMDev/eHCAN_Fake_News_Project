import argparse, html, re, unicodedata, json, hashlib
from pathlib import Path
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
SEED, MIN_WORDS = 42, 50
LABEL_MAP = {0:'REAL',1:'FAKE'}
# Remove recognizable markup, not every mention of an agency in prose.
DATELINE = re.compile(r'^\s*(?:[A-Z][A-Z .,’\'\-/]{1,70}\s*)?\(\s*(?i:Reuters|AP|AFP)\s*\)\s*[-–—:]?\s*')
BARE_DATELINE = re.compile(r'^\s*[A-Z][A-Z .,’\'\-/]{1,45}\s+[-–—]\s+')
AGENCY = re.compile(r'\(\s*(?:Reuters|AP|AFP)\s*\)',re.I)
MARKUP = re.compile(r'\[\s*(?:VIDEO|PHOTO|PHOTOS|IMAGE|WATCH)\s*\]',re.I)
URL = re.compile(r'(?:https?://|www\.)[^\s<>]+',re.I)
CREDIT = re.compile(r'(?im)^\s*(?:featured image|image credit|photo credit|image source|photo source)\s*[:\-–]?[^\n]*$')
CREDIT_TAIL = re.compile(r'(?i)\b(?:featured image|image credit|photo credit|image source|photo source)\s*[:\-–]?[^\n]{0,250}\Z')
TAG = re.compile(r'</?(?:p|br|div|span|a|img|strong|em|b|i|h[1-6]|blockquote|ul|li)(?:\s[^<>]*?)?\s*/?>',re.I)
def clean_text(text):
    if not isinstance(text,str): return ''
    s=unicodedata.normalize('NFKC',html.unescape(text)).replace('\r\n','\n').replace('\r','\n')
    for pattern in (TAG,DATELINE,BARE_DATELINE,AGENCY,MARKUP,URL,CREDIT,CREDIT_TAIL): s=pattern.sub(' ',s)
    return ' '.join(s.split())
def canonical(text): return ' '.join(re.findall(r'\w+',text.casefold()))
def digest(text): return hashlib.sha256(canonical(text).encode()).hexdigest()
def prepare(csv_path,output):
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    raw=pd.read_csv(csv_path); assert set(raw.label.unique())=={0,1}
    df=raw.rename(columns={'Unnamed: 0':'article_id'})[['article_id','title','text','label']].copy()
    assert df.article_id.is_unique
    df['text']=df.text.map(clean_text); df['title']=df.title.map(clean_text)
    df['n_words']=df.text.str.split().str.len()
    report={'raw_rows':len(df),'raw_labels':raw.label.value_counts().to_dict(),'min_words':MIN_WORDS}
    df=df[df.n_words>=MIN_WORDS].copy(); report['after_length_filter']=len(df)
    df['body_hash']=df.text.map(digest)
    conflicts=df.groupby('body_hash').label.nunique(); bad=conflicts[conflicts>1].index
    report['conflicting_body_groups']=len(bad); report['conflicting_rows_removed']=int(df.body_hash.isin(bad).sum())
    df=df[~df.body_hash.isin(bad)].copy(); before=len(df)
    df=df.sort_values('article_id').drop_duplicates('body_hash').copy(); report['duplicate_rows_removed']=before-len(df)
    df['group_id']=['title:'+digest(t) if canonical(t) else 'body:'+h for t,h in zip(df.title,df.body_hash)]
    a,b=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=SEED).split(df,groups=df.group_id)); train,other=df.iloc[a],df.iloc[b]
    a,b=next(GroupShuffleSplit(n_splits=1,test_size=.5,random_state=SEED).split(other,groups=other.group_id))
    splits={'train':train,'val':other.iloc[a],'test':other.iloc[b]}
    for i,(name,part) in enumerate(splits.items()):
        assert set(part.label)=={0,1}
        for prev in list(splits.values())[:i]:
            assert not set(part.group_id)&set(prev.group_id) and not set(part.body_hash)&set(prev.body_hash)
        part.to_csv(output/f'{name}.csv',index=False)
    report['splits']={name:{'rows':len(part),'labels':part.label.value_counts().to_dict()} for name,part in splits.items()}
    report['cleaned_rows']=len(df)
    report['remaining_markers_body']={name:df.text.str.contains(p,case=False,regex=True).groupby(df.label).sum().astype(int).to_dict() for name,p in {'Reuters_any':r'\bReuters\b','Reuters_parenthetical':r'\(\s*Reuters\s*\)','credit_phrases':r'\b(?:featured image|image credit|photo credit)\b','video_marker':r'\[\s*VIDEO\s*\]','url':r'https?://'}.items()}
    (output/'audit.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2)); return report
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--csv',required=True); p.add_argument('--out',default='data/processed'); a=p.parse_args(); prepare(a.csv,a.out)
