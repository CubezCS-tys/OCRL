"""A tiny conditional VAE that writes an Arabic word as a 32x128 image from its letters plus a random style vector."""
import torch, torch.nn as nn, torch.nn.functional as F

LETTERS = "ءآأؤإئابةتثجحخدذرزسشصضطظعغفقكلمنهوىي"
STOI = {c: i + 1 for i, c in enumerate(LETTERS)}  # 0 = padding
MAXLEN, ZDIM, D = 7, 16, 128


def encode_text(words):
    t = torch.zeros(len(words), MAXLEN, dtype=torch.long)
    for i, w in enumerate(words):
        for j, c in enumerate(w[:MAXLEN]):
            t[i, j] = STOI[c]
    return t


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.sa = nn.MultiheadAttention(D, 4, batch_first=True)
        self.ca = nn.MultiheadAttention(D, 4, batch_first=True)
        self.n1, self.n2, self.n3 = nn.LayerNorm(D), nn.LayerNorm(D), nn.LayerNorm(D)
        self.ff = nn.Sequential(nn.Linear(D, 2 * D), nn.GELU(), nn.Linear(2 * D, D))

    def forward(self, q, mem, pad):
        h = self.n1(q); q = q + self.sa(h, h, h)[0]
        h = self.n2(q); q = q + self.ca(h, mem, mem, key_padding_mask=pad)[0]
        return q + self.ff(self.n3(q))


def up(cin, cout):
    return nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.GELU())


class Writer(nn.Module):
    def __init__(self):
        super().__init__()
        # text reader: letter embedding + small bidirectional GRU
        self.emb = nn.Embedding(len(LETTERS) + 1, 64, padding_idx=0)
        self.pos = nn.Parameter(torch.randn(MAXLEN, 64) * 0.1)
        self.gru = nn.GRU(64, D // 2, batch_first=True, bidirectional=True)
        # image encoder (only used in training): image -> style mean / log-variance
        self.enc = nn.Sequential(nn.Conv2d(1, 32, 4, 2, 1), nn.GELU(), nn.Conv2d(32, 64, 4, 2, 1), nn.GroupNorm(8, 64), nn.GELU(),
                                 nn.Conv2d(64, 96, 4, 2, 1), nn.GroupNorm(8, 96), nn.GELU(), nn.Conv2d(96, 128, 4, 2, 1), nn.GELU(),
                                 nn.AdaptiveAvgPool2d((1, 4)), nn.Flatten(), nn.Linear(512 + D, 2 * ZDIM))
        # decoder: 32 column queries (one per 4 px of width) read the letters by attention
        self.cols = nn.Parameter(torch.randn(32, D) * 0.1)
        self.zq = nn.Linear(ZDIM, D)
        self.blocks = nn.ModuleList([Block() for _ in range(3)])
        self.tomap = nn.Linear(D, 64 * 8)  # each column becomes an 8-row strip of 64 channels -> 64x8x32
        self.film = nn.Linear(ZDIM, 2 * 64)
        self.mid = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.GELU())
        self.up1, self.up2 = up(64, 48), up(48, 24)
        self.out = nn.Conv2d(24, 1, 3, padding=1)

    def read(self, txt):
        pad = txt == 0
        h, _ = self.gru(self.emb(txt) + self.pos)
        return h, pad

    def decode(self, mem, pad, z):
        B = z.shape[0]
        q = self.cols.unsqueeze(0).expand(B, -1, -1) + self.zq(z).unsqueeze(1)
        for b in self.blocks:
            q = b(q, mem, pad)
        m = self.tomap(q).view(B, 32, 64, 8).permute(0, 2, 3, 1)  # B,64,8,32
        g, bta = self.film(z).chunk(2, -1)
        m = m * (1 + g[:, :, None, None]) + bta[:, :, None, None]
        return self.out(self.up2(self.up1(m + self.mid(m))))  # logits, B,1,32,128

    def forward(self, img, txt):
        mem, pad = self.read(txt)
        pooled = (mem * (~pad).unsqueeze(-1)).sum(1) / (~pad).sum(1, keepdim=True)
        e = self.enc[:-1](img)
        mu, lv = self.enc[-1](torch.cat([e, pooled], 1)).chunk(2, -1)
        z = mu + torch.randn_like(mu) * (0.5 * lv).exp()
        return self.decode(mem, pad, z), mu, lv

    @torch.no_grad()
    def write(self, words, z):
        mem, pad = self.read(encode_text(words))
        return torch.sigmoid(self.decode(mem, pad, z))
