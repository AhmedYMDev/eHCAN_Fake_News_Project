"""13 article features: 12 paper-derived statistics + VADER compound."""
import math
from collections import Counter
from functools import lru_cache
from nltk.sentiment import SentimentIntensityAnalyzer
FEATURE_NAMES=['uppercase_ratio','log_word_count','digit_ratio','period_rate','exclamation_rate','question_rate','noun_ratio','adjective_ratio','verb_ratio','pronoun_ratio','proper_noun_ratio','adverb_ratio','vader_compound']
@lru_cache(maxsize=1)
def sentiment(): return SentimentIntensityAnalyzer()
def features_from_doc(doc):
    text=doc.text; words=[t for t in doc if not t.is_space and not t.is_punct]; n=len(words)
    c=Counter(t.pos_ for t in words); chars=max(1,sum(not x.isspace() for x in text)); den=max(1,n)
    return [sum(x.isupper() for x in text)/chars, math.log1p(n),sum(x.isdigit() for x in text)/chars, text.count('.')/den,text.count('!')/den,text.count('?')/den,*[c[p]/den for p in ('NOUN','ADJ','VERB','PRON','PROPN','ADV')],sentiment().polarity_scores(text)['compound']]
