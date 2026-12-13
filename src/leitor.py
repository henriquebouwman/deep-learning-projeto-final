"""Leitor do visor: CRNN + CTC, displays sintéticos de 7 segmentos e decodificação com confiança.
Adaptado de experiments/leitor_ctc do GridVision. O espaço separa a função da leitura ('03 007237')."""
import random

import cv2
import numpy as np
import torch
import torch.nn as nn

H, W = 32, 128
ALFABETO = "0123456789 "


class CRNN(nn.Module):
    def __init__(self, classes=len(ALFABETO) + 1):
        super().__init__()

        def bloco(i, o, pool=None):
            return [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True)] + ([nn.MaxPool2d(pool)] if pool else [])
        self.cnn = nn.Sequential(*bloco(1, 32, 2), *bloco(32, 64, 2), *bloco(64, 128), *bloco(128, 128, (2, 1)),
                                 *bloco(128, 192), *bloco(192, 192, (2, 1)), nn.Dropout2d(0.1))
        self.rnn = nn.LSTM(192 * 2, 128, num_layers=2, bidirectional=True, batch_first=True, dropout=0.2)
        self.saida = nn.Linear(256, classes)  # índice 0 = branco da CTC

    def forward(self, x):                     # (N, 1, 32, 128)
        f = self.cnn(x)                       # (N, 192, 2, 32): a largura vira o eixo do tempo
        f = f.permute(0, 3, 1, 2).flatten(2)  # (N, 32, 384)
        return self.saida(self.rnn(f)[0])     # (N, 32, 12), logits


def preparar(cinza):
    """Recorte em cinza -> 1x32x128, sem distorcer (completa com a cor da borda)."""
    h, w = cinza.shape
    nw = max(1, min(W, int(round(w * H / h))))
    r = cv2.resize(cinza, (nw, H), interpolation=cv2.INTER_AREA if h > H else cv2.INTER_CUBIC)
    if nw < W:
        r = cv2.copyMakeBorder(r, 0, 0, 0, W - nw, cv2.BORDER_REPLICATE)
    r = r.astype(np.float32) / 255.0
    return torch.from_numpy((r - r.mean()) / (r.std() + 1e-6))[None]


def lote(itens):
    x = torch.stack([preparar(i) for i, _ in itens])
    alvo = torch.tensor([ALFABETO.index(c) + 1 for _, r in itens for c in r], dtype=torch.long)
    comp = torch.tensor([len(r) for _, r in itens], dtype=torch.long)
    return x, alvo, comp


def perda_ctc(logits, alvo, comp):
    lp = logits.log_softmax(-1).permute(1, 0, 2)  # a CTCLoss quer (T, N, C)
    t = torch.full((logits.shape[0],), logits.shape[1], dtype=torch.long)
    return nn.functional.ctc_loss(lp, alvo, t, comp, blank=0, zero_infinity=True)


def decodificar(logits):
    """CTC gulosa: [(texto, confiança)]; confiança = produto das probabilidades dos símbolos emitidos."""
    saida = []
    for b, i in zip(*logits.softmax(-1).max(-1)):
        s, conf, ant = "", 1.0, 0
        for pb, k in zip(b.tolist(), i.tolist()):
            if k != ant and k != 0:
                s += ALFABETO[k - 1]; conf *= pb
            ant = k
        s = " ".join(s.split())
        saida.append((s, conf if s else 0.0))
    return saida


@torch.no_grad()
def ler(modelo, imgs):
    modelo.eval(); out = []
    for i in range(0, len(imgs), 128):
        out += decodificar(modelo(torch.stack([preparar(x) for x in imgs[i:i + 128]])))
    return out


def leitura(texto):
    return texto.split()[-1] if texto else ""


def acerta(pred, real):
    """Leitura exata. Sem espaço no texto lido (OCR que juntou tudo), basta terminar na leitura: critério a favor dele."""
    return leitura(pred) == leitura(real) if " " in pred else bool(pred) and pred.endswith(leitura(real))


# ---------- dados sintéticos e aumento ----------
SEG = {"0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc", "5": "afgcd", "6": "afgedc",
       "7": "abc", "8": "abcdefg", "9": "abcdfg"}
PTS = {"a": [(0, 0), (1, 0)], "b": [(1, 0), (1, .5)], "c": [(1, .5), (1, 1)], "d": [(0, 1), (1, 1)],
       "e": [(0, .5), (0, 1)], "f": [(0, 0), (0, .5)], "g": [(0, .5), (1, .5)]}


def _digito(img, x, y, w, h, t, d, cor, inclina):
    for s in SEG[d]:
        (x0, y0), (x1, y1) = PTS[s]
        cv2.line(img, (int(x + x0 * w + inclina * (1 - y0) * h), int(y + y0 * h)),
                 (int(x + x1 * w + inclina * (1 - y1) * h), int(y + y1 * h)), cor, t, cv2.LINE_AA)


def sintetico(rnd):
    """Um visor de 7 segmentos e o texto visível (função opcional + leitura com zeros à esquerda)."""
    n = rnd.randint(4, 8)
    lei = "".join(rnd.choice("0123456789") for _ in range(n))
    if rnd.random() < 0.5:
        z = rnd.randint(1, n - 1); lei = "0" * z + lei[z:]
    funcao = rnd.choice(["03", "03", "03", "01", "02", "24", "88"]) if rnd.random() < 0.45 else ""
    texto = funcao + lei
    dh = rnd.randint(28, 48); dw = int(dh * rnd.uniform(0.45, 0.62)); esp = int(dw * rnd.uniform(0.25, 0.5))
    gap = int(dw * rnd.uniform(0.8, 2.0)) if funcao else 0
    fundo = rnd.randint(120, 230) if rnd.random() < 0.7 else rnd.randint(10, 60)
    cor = max(0, fundo - rnd.randint(70, 140)) if fundo > 100 else min(255, fundo + rnd.randint(90, 200))
    img = np.full((dh + 30, len(texto) * (dw + esp) + gap + 40), fundo, np.uint8)
    t = max(2, int(dw * rnd.uniform(0.12, 0.22))); inc = rnd.uniform(0, 0.15)
    xs, x = [], 20 + rnd.randint(-5, 5)
    for i in range(len(texto)):
        xs.append(x); x += dw + esp + (gap if funcao and i == 1 else 0)
    if rnd.random() < 0.5:  # segmentos apagados ("fantasma") do LCD
        for xi in xs:
            _digito(img, xi, 15, dw, dh, t, "8", int(fundo + (cor - fundo) * rnd.uniform(0.04, 0.12)), inc)
    for xi, ch in zip(xs, texto):
        _digito(img, xi, 15, dw, dh, t, ch, int(cor), inc)
    return _sujar(img, rnd), (funcao + " " + lei if funcao else lei)


def _sujar(img, rnd):
    """Luz, perspectiva leve, baixa resolução, desfoque, ruído e JPEG."""
    h, w = img.shape
    img = np.clip(img + np.linspace(rnd.uniform(-40, 40), rnd.uniform(-40, 40), w)[None].repeat(h, 0), 0, 255).astype(np.uint8)
    u = lambda: rnd.uniform(0, 0.06)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[u() * w, u() * h], [w - u() * w, u() * h], [w - u() * w, h - u() * h], [u() * w, h - u() * h]])
    img = cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (w, h), borderMode=cv2.BORDER_REPLICATE)
    esc = rnd.uniform(0.35, 0.9)
    img = cv2.resize(img, (max(8, int(w * esc)), max(8, int(h * esc))), interpolation=cv2.INTER_AREA)
    if rnd.random() < 0.7:
        k = rnd.choice([3, 3, 5]); img = cv2.GaussianBlur(img, (k, k), 0)
    img = np.clip(img + np.random.normal(0, rnd.uniform(2, 14), img.shape), 0, 255).astype(np.uint8)
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, rnd.randint(25, 85)])[1], cv2.IMREAD_GRAYSCALE)


def aumentar(cinza, rnd):
    h, w = cinza.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), rnd.uniform(-4, 4), rnd.uniform(0.92, 1.06))
    m[:, 2] += (rnd.uniform(-0.04, 0.04) * w, rnd.uniform(-0.06, 0.06) * h)
    r = cv2.warpAffine(cinza, m, (w, h), borderMode=cv2.BORDER_REPLICATE)
    r = cv2.convertScaleAbs(r, alpha=rnd.uniform(0.7, 1.3), beta=rnd.uniform(-30, 30))
    return cv2.GaussianBlur(r, (3, 3), 0) if rnd.random() < 0.3 else r


def treinar(transcritos, pseudo, semente, passos, lr=2e-3, log=500):
    """Do zero, número fixo de passos e cosseno na taxa; nenhuma escolha olha a validação.
    Lote de 48: 16 transcritos, 16 pseudo-rótulos e 16 sintéticos."""
    rnd = random.Random(semente); np.random.seed(semente); torch.manual_seed(semente)
    m = CRNN()
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    ag = torch.optim.lr_scheduler.CosineAnnealingLR(opt, passos, eta_min=lr * 0.02)
    m.train()
    for p in range(1, passos + 1):
        itens = ([(aumentar(i, rnd), r) for i, r in rnd.sample(transcritos, 16)]
                 + [(aumentar(i, rnd), r) for i, r in rnd.sample(pseudo, 16)] + [sintetico(rnd) for _ in range(16)])
        x, alvo, comp = lote(itens)
        perda = perda_ctc(m(x), alvo, comp)
        opt.zero_grad(); perda.backward(); nn.utils.clip_grad_norm_(m.parameters(), 5.0); opt.step(); ag.step()
        if p % log == 0:
            print(f"  semente {semente}  passo {p}  perda {perda.item():.3f}", flush=True)
    return m


assert acerta("03 007237", "007237") and acerta("03007237", "03 007237") and not acerta("", "1")
