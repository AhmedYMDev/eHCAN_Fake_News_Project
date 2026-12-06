"""eHCAN: hierarchical attention network (CNN + BiGRU + attention) with stylistic features."""
import torch
import torch.nn as nn


class Attention(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.proj = nn.Linear(d, d)
        self.ctx = nn.Linear(d, 1, bias=False)

    def forward(self, h, mask):
        a = self.ctx(torch.tanh(self.proj(h))).squeeze(-1).masked_fill(~mask, -1e4)
        w = torch.softmax(a, -1)
        return (w.unsqueeze(-1) * h).sum(1), w


class EHCAN(nn.Module):
    """x: [B,48,50] long, f: [B,13] float -> logits [B], sentence attention [B,48].

    n_feat: 0 = text only, 12 = text + style, 13 = text + style + VADER.
    """

    def __init__(self, E, n_feat=0, hid=64, conv=128, drop=0.4, freeze_emb=True):
        super().__init__()
        self.emb = nn.Embedding.from_pretrained(E.clone(), freeze=freeze_emb, padding_idx=0)
        self.drop = nn.Dropout(drop)
        self.conv = nn.Conv1d(E.size(1), conv, 3, padding=1)
        self.wgru = nn.GRU(conv, hid, batch_first=True, bidirectional=True)
        self.watt = Attention(2 * hid)
        self.sgru = nn.GRU(2 * hid, hid, batch_first=True, bidirectional=True)
        self.satt = Attention(2 * hid)
        self.nf = n_feat
        self.fproj = nn.Sequential(nn.Linear(n_feat, 32), nn.ReLU()) if n_feat else None
        self.out = nn.Linear(2 * hid + (32 if n_feat else 0), 1)

    def forward(self, x, f, return_word_attention=False):
        B, S, W = x.shape
        wm = x > 0
        sm = wm.any(-1)
        keep = sm.view(-1)
        e = self.drop(self.emb(x.view(B * S, W)[keep]))
        c = torch.relu(self.conv(e.transpose(1, 2))).transpose(1, 2)
        h, _ = self.wgru(c)
        v, wa = self.watt(h, wm.view(B * S, W)[keep])
        sv = v.new_zeros(B * S, v.size(-1))
        sv[keep] = v
        hs, _ = self.sgru(self.drop(sv.view(B, S, -1)))
        d, sa = self.satt(hs, sm)
        if self.nf:
            d = torch.cat([d, self.fproj(f[:, :self.nf].clamp(-5, 5))], -1)
        logits = self.out(self.drop(d)).squeeze(-1)
        if return_word_attention:
            full = wa.new_zeros(B * S, W)
            full[keep] = wa
            return logits, sa, full.view(B, S, W)
        return logits, sa
