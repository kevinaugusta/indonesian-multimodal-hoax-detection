"""Deploy Streamlit: deteksi hoaks politik Indonesia multimodal (model Tabel 8 naskah JADS).

Jalankan dari folder ini:  streamlit run app.py
Model yang dimuat sama dengan Tabel 8: 4 unimodal (U-T1, U-T2, U-I1, U-I2) dan 6 hybrid regularized
(DL-B1/DL-B2/DL-B3 x input judul+body+OCR atau judul+OCR). Model final = DL-B2, judul + body + OCR.
Fitur encoder beku (IndoBERT, ResNet-18, EfficientNet-B0) untuk 502 pasangan uji sudah diekstrak di data/deploy_fitur.npz.
"""
import json
import os
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence

APP = Path(__file__).resolve().parent
# Bobot (*.pt) dan data deploy tidak disimpan di git. Bila belum ada, app mengunduhnya dari
# Hugging Face saat start; folder lain bisa dipakai lewat HOAX_MODELS_DIR / HOAX_DATA_DIR.
MODELS = Path(os.environ.get('HOAX_MODELS_DIR', APP / 'models'))
DATA = Path(os.environ.get('HOAX_DATA_DIR', APP / 'data'))
HF_MODEL = 'AntoniusJeffri/indonesian-multimodal-hoax-detection'           # bobot head (*.pt)
HF_DATA = 'AntoniusJeffri/indonesian-multimodal-hoax-detection-demo'       # data demo ringan (dataset)
LABEL = {'hoax': 0, 'real': 1}
NAMA_LABEL = {0: 'hoaks', 1: 'real'}
FINAL = 'R2_title_body_OCR/DL-B2'
torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))

# Kunci, jenis, encoder, input teks, nama tampil
SPEC = {
    'U-T1': ('uni', 'bilstm', 'clean_ocr', 'U-T1 · BiLSTM (teks saja)', 'Unimodal'),
    'U-T2': ('uni', 'indobert', 'clean_ocr', 'U-T2 · IndoBERT (teks saja)', 'Unimodal'),
    'U-I1': ('uni', 'resnet18', None, 'U-I1 · ResNet-18 (gambar saja)', 'Unimodal'),
    'U-I2': ('uni', 'efficientnet_b0', None, 'U-I2 · EfficientNet-B0 (gambar saja)', 'Unimodal'),
    'R2_title_body_OCR/DL-B1': ('fusion', 'bilstm', 'clean_ocr', 'DL-B1 · BiLSTM + ResNet-18', 'Judul + body + OCR'),
    'R2_title_body_OCR/DL-B2': ('fusion', 'indobert', 'clean_ocr', 'DL-B2 · IndoBERT + ResNet-18 (model final)', 'Judul + body + OCR'),
    'R2_title_body_OCR/DL-B3': ('fusion', 'indobert', 'clean_ocr', 'DL-B3 · IndoBERT + EfficientNet-B0', 'Judul + body + OCR'),
    'R2_title_OCR/DL-B1': ('fusion', 'bilstm', 'title_ocr', 'DL-B1 · BiLSTM + ResNet-18', 'Judul + OCR'),
    'R2_title_OCR/DL-B2': ('fusion', 'indobert', 'title_ocr', 'DL-B2 · IndoBERT + ResNet-18', 'Judul + OCR'),
    'R2_title_OCR/DL-B3': ('fusion', 'indobert', 'title_ocr', 'DL-B3 · IndoBERT + EfficientNet-B0', 'Judul + OCR'),
}
IMAGE_OF = {'R2_title_body_OCR/DL-B1': 'resnet18', 'R2_title_body_OCR/DL-B2': 'resnet18', 'R2_title_body_OCR/DL-B3': 'efficientnet_b0',
            'R2_title_OCR/DL-B1': 'resnet18', 'R2_title_OCR/DL-B2': 'resnet18', 'R2_title_OCR/DL-B3': 'efficientnet_b0',
            'U-T1': 'resnet18', 'U-T2': 'resnet18', 'U-I1': 'resnet18', 'U-I2': 'efficientnet_b0'}
# Macro-F1 Tabel 8 naskah (dibulatkan 3 desimal), untuk pencocokan
NASKAH_F1 = {'U-T1': .895, 'U-T2': .958, 'U-I1': .922, 'U-I2': .886, 'R2_title_body_OCR/DL-B1': .911, 'R2_title_body_OCR/DL-B2': .962,
             'R2_title_body_OCR/DL-B3': .970, 'R2_title_OCR/DL-B1': .849, 'R2_title_OCR/DL-B2': .920, 'R2_title_OCR/DL-B3': .936}


# ---------------- arsitektur head (identik dengan pelatihan) ----------------
def words(value):
    return re.findall(r'\w+|[^\w\s]', str(value).casefold())


def sequence(base, ocr, max_tokens=256):
    primary, secondary = words(base), words(ocr)
    reserved = min(len(secondary), 96, max_tokens)
    return primary[:max_tokens - reserved] + secondary[:reserved] or ['<UNK>']


def text_rows(frame, mode):
    base = frame.title_clean if mode == 'title_ocr' else frame.text_clean_base
    return [sequence(b, o) for b, o in zip(base, frame.ocr_clean)]


class Bilstm(nn.Module):
    def __init__(self, size, cfg):
        super().__init__()
        self.embedding = nn.Embedding(size, cfg['embedding_dim'], padding_idx=0)
        self.lstm = nn.LSTM(cfg['embedding_dim'], cfg['lstm_hidden'], batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(cfg['dropout']); self.output_dim = 2 * cfg['lstm_hidden']

    def forward(self, ids, lengths):
        packed = pack_padded_sequence(self.embedding(ids), lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (hidden, _) = self.lstm(packed)
        return self.dropout(torch.cat([hidden[-2], hidden[-1]], 1))


class Fusion(nn.Module):
    def __init__(self, image_dim, cfg, vocab_size=None):
        super().__init__()
        self.bilstm = Bilstm(vocab_size, cfg) if vocab_size is not None else None
        text_dim = self.bilstm.output_dim if self.bilstm is not None else 768
        h, d = cfg['head_hidden'], cfg['dropout']
        self.text_projection = nn.Sequential(nn.Linear(text_dim, h), nn.LayerNorm(h), nn.ReLU())
        self.image_projection = nn.Sequential(nn.Linear(image_dim, h), nn.LayerNorm(h), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(d), nn.Linear(2 * h + 1, h), nn.ReLU(), nn.Dropout(d), nn.Linear(h, 2))

    def forward(self, image, clip, ids=None, lengths=None, text=None):
        feature = self.bilstm(ids, lengths) if self.bilstm is not None else text
        return self.head(torch.cat([self.text_projection(feature), self.image_projection(image), clip], 1))


class Unimodal(nn.Module):
    def __init__(self, encoder, dimension, cfg, vocab_size=None):
        super().__init__()
        self.encoder = encoder
        self.bilstm = Bilstm(vocab_size, cfg) if encoder == 'bilstm' else None
        h = cfg['head_hidden']
        self.projection = nn.Sequential(nn.Linear(self.bilstm.output_dim if self.bilstm else dimension, h), nn.LayerNorm(h), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(cfg['dropout']), nn.Linear(h, h), nn.ReLU(), nn.Dropout(cfg['dropout']), nn.Linear(h, 2))

    def forward(self, image, clip, ids=None, lengths=None, text=None):
        feature = self.bilstm(ids, lengths) if self.encoder == 'bilstm' else (text if self.encoder == 'indobert' else image)
        return self.head(self.projection(feature))


# ---------------- data & inferensi ----------------
def read_csv(path):
    return pd.read_csv(path, dtype={'id': str}, keep_default_na=False)


@st.cache_resource
def load_all():
    rec = read_csv(DATA / 'deploy_records.csv')
    z = np.load(DATA / 'deploy_fitur.npz')
    assert z['ids'].tolist() == rec.id.tolist()
    bank = {k: z[k].astype(np.float32) for k in z.files if k != 'ids' and not k.startswith('tok_')}
    # Versi data ringan (demo publik): token BiLSTM sudah dihitung, teks artikel lengkap tidak disertakan.
    # tok_<kosakata>_flat + tok_<kosakata>_offsets -> daftar id token per pasangan.
    for v in ['R2_title_body_OCR', 'R2_title_OCR']:
        if f'tok_{v}_flat' in z.files:
            flat, off = z[f'tok_{v}_flat'], z[f'tok_{v}_offsets']
            bank[f'tok_{v}'] = [flat[off[i]:off[i + 1]].tolist() for i in range(len(off) - 1)]
    stats = json.loads((MODELS / 'train_only_statistics.json').read_text())
    clip = ((rec.clip_cosine.astype(np.float32) - stats['clip_mean']) / stats['clip_std']).to_numpy().reshape(-1, 1)
    cfg = json.loads((MODELS / FINAL / 'contract.json').read_text())['configuration']
    vocab = {v: json.loads((MODELS / v / 'vocabulary.json').read_text(encoding='utf-8')) for v in ['R2_title_body_OCR', 'R2_title_OCR']}
    nets = {}
    for key, (kind, enc, mode, _, _) in SPEC.items():
        dim = bank[f'{IMAGE_OF[key]}_cropped'].shape[1]
        if kind == 'fusion':
            v = key.split('/')[0]
            net = Fusion(dim, cfg, len(vocab[v]) if enc == 'bilstm' else None); path = MODELS / key / 'best.pt'
        else:
            net = Unimodal(enc if enc != 'resnet18' and enc != 'efficientnet_b0' else 'image', dim if enc in ('resnet18', 'efficientnet_b0') else 768,
                           cfg, len(vocab['R2_title_body_OCR']) if enc == 'bilstm' else None); path = MODELS / 'unimodal' / key / 'best.pt'
        net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)); nets[key] = net.eval()
    return rec, bank, clip, vocab, nets


@torch.inference_mode()
def hoax_probability(key, rec, bank, clip, vocab, net, rows=None):
    kind, enc, mode, _, _ = SPEC[key]
    idx = np.arange(len(rec)) if rows is None else np.asarray(rows)
    tokens = None
    if enc == 'bilstm':
        name = key.split('/')[0] if kind == 'fusion' else 'R2_title_body_OCR'
        if f'tok_{name}' in bank:
            tokens = [bank[f'tok_{name}'][i] for i in idx]
        else:
            voc = vocab[name]
            tokens = [[voc.get(w, 1) for w in row] for row in text_rows(rec.iloc[idx], mode)]
    image = torch.from_numpy(bank[f'{IMAGE_OF[key]}_cropped'][idx])
    text = torch.from_numpy(bank[mode][idx]) if (enc == 'indobert') else None
    cl = torch.from_numpy(clip[idx])
    out = []
    for s in range(0, len(idx), 64):
        sl = slice(s, s + 64); ids = lengths = None
        if tokens is not None:
            rows_ = [torch.tensor(t, dtype=torch.long) for t in tokens[sl]]
            ids, lengths = pad_sequence(rows_, batch_first=True), torch.tensor([len(t) for t in rows_])
        logits = net(image[sl], cl[sl], ids, lengths, None if text is None else text[sl])
        out.append(torch.softmax(logits, 1)[:, 0].numpy())
    return np.concatenate(out)


def macro_f1(y, p):
    s = []
    for c in (0, 1):
        tp = np.sum((p == c) & (y == c)); d = 2 * tp + np.sum((p == c) & (y != c)) + np.sum((p != c) & (y == c))
        s.append(0.0 if d == 0 else 2 * tp / d)
    return float(np.mean(s))


def bootstrap_ci(y, p, reps=5000, seed=42):
    rng = np.random.default_rng(seed); n = len(y)
    return np.percentile([macro_f1(y[i], p[i]) for i in (rng.integers(0, n, n) for _ in range(reps))], [2.5, 97.5]).tolist()


def mcnemar_p(y, a, b):
    ra, rb = a == y, b == y; x, z = int((ra & ~rb).sum()), int((~ra & rb).sum())
    return 1.0 if x + z == 0 else float(binomtest(x, x + z, .5).pvalue)


@st.cache_data
def evaluasi():
    rec, bank, clip, vocab, nets = load_all()
    prob = {k: hoax_probability(k, rec, bank, clip, vocab, nets[k]) for k in SPEC}
    pred = {k: np.where(p >= .5, 0, 1) for k, p in prob.items()}
    elig = rec.metric_eligible.astype(str).eq('True').to_numpy()
    y = rec.label.map(LABEL).to_numpy()
    # pencocokan dengan arsip prediksi saat eksperimen
    arsip = read_csv(DATA / 'arsip_prediksi_deploy.csv'); arsip = arsip[arsip.metric_eligible.astype(str).eq('True')]
    cocok = {}
    for k in SPEC:
        if k.startswith('U-'):
            a = read_csv(MODELS / 'unimodal' / k / 'deploy_predictions.csv'); pa = a.prediction_id.astype(int).to_numpy()
        else:
            a = arsip[arsip.checkpoint.eq(k)]; pa = a.prediction.map(LABEL).to_numpy()
        cocok[k] = bool((a.id.to_numpy() == rec.id[elig].to_numpy()).all() and (pa == pred[k][elig]).all())
    ye, fin = y[elig], pred[FINAL][elig]
    rows = []
    for k, (_, _, _, nama, grup) in SPEC.items():
        p = pred[k][elig]; lo, hi = bootstrap_ci(ye, p); cm = confusion_matrix(ye, p, labels=[0, 1])
        rows.append({'Input': grup, 'Model': nama, 'key': k, 'Macro-F1': macro_f1(ye, p), 'CI 2,5%': lo, 'CI 97,5%': hi,
                     'Recall hoaks': cm[0, 0] / cm[0].sum(), 'Recall real': cm[1, 1] / cm[1].sum(),
                     'Hoaks terlewat': int(cm[0, 1]), 'Alarm palsu': int(cm[1, 0]),
                     'McNemar p vs final': np.nan if k == FINAL else mcnemar_p(ye, p, fin),
                     'Naskah': NASKAH_F1[k], 'Sama dgn arsip': cocok[k]})
    return pd.DataFrame(rows), prob, pred, elig, y


def plot_cm(cm, judul, ax=None, small=False):
    own = ax is None
    if own: fig, ax = plt.subplots(figsize=(3.6, 3.1))
    ax.imshow(cm, cmap='Blues', vmin=0, vmax=max(cm.sum(1)))
    for i in range(2):
        for j in range(2):
            pct = cm[i, j] / cm[i].sum()
            ax.text(j, i, f'{cm[i, j]}' if small else f'{cm[i, j]}\n({pct:.1%})', ha='center', va='center', fontsize=9 if small else 11,
                    color='white' if cm[i, j] > .6 * max(cm.sum(1)) else 'black')
    ax.set_xticks([0, 1], ['hoaks', 'real']); ax.set_yticks([0, 1], ['hoaks', 'real'])
    ax.set_xlabel('Prediksi'); ax.set_ylabel('Aktual'); ax.set_title(judul, fontsize=9 if small else 10)
    if own:
        fig.tight_layout(); return fig


# ---------------- UI ----------------
st.set_page_config(page_title='Deteksi Hoaks Politik Indonesia', layout='wide')
st.title('Deteksi Hoaks Politik Indonesia · Multimodal (Tabel 8)')


@st.cache_resource(show_spinner='Mengunduh bobot model dan data demo dari Hugging Face...')
def unduh_aset():
    """Bobot (HF model repo) dan data demo ringan (HF dataset repo) diunduh sekali bila belum ada."""
    try:
        from huggingface_hub import snapshot_download
        if not (MODELS / FINAL / 'best.pt').is_file():
            snapshot_download(HF_MODEL, local_dir=MODELS, allow_patterns=['*.pt'])
        if not (DATA / 'deploy_records.csv').is_file():
            snapshot_download(HF_DATA, repo_type='dataset', local_dir=DATA, allow_patterns=['*.npz', '*.csv'])
    except Exception as error:  # offline / repo tidak tersedia: pesan di bawah menjelaskan berkas yang hilang
        return str(error)
    return None


_gagal = unduh_aset()
_hilang = [p for p in [MODELS / FINAL / 'best.pt', DATA / 'deploy_records.csv', DATA / 'deploy_fitur.npz'] if not p.is_file()]
if _hilang:
    st.error('Bobot model atau data deploy belum ada (tidak disimpan di git). Berkas yang dicari:\n\n'
             + '\n'.join(f'- `{p}`' for p in _hilang) + '\n\nLihat README bagian "Run it".'
             + (f'\n\nUnduhan otomatis gagal: {_gagal}' if _gagal else ''))
    st.stop()
with st.spinner('Memuat 10 model dan menilai 502 pasangan uji...'):
    tabel, PROB, PRED, ELIG, Y = evaluasi()
    REC = load_all()[0]

keys = list(SPEC)
key = st.sidebar.selectbox('Model', keys, index=keys.index(FINAL), format_func=lambda k: f'{SPEC[k][3]} · {SPEC[k][4]}')
st.sidebar.caption('Model final: DL-B2 (IndoBERT + ResNet-18 + cosine CLIP, dropout 0,50) dengan input judul + body + OCR. '
                   'Model lain adalah pembanding dengan perlakuan yang sama. Ambang hoaks: probabilitas ≥ 0,5.')
st.sidebar.caption(f'Set deploy: {len(REC)} pasangan; {int(ELIG.sum())} lolos audit kualitas input dan overlap '
                   f'({int((Y[ELIG] == 0).sum())} hoaks, {int((Y[ELIG] == 1).sum())} real) dan dipakai untuk metrik.')

tab8, tabcm, tabpair, tabnew = st.tabs(['Tabel 8 · 241 pasangan', 'Confusion matrix', 'Per pasangan', 'Pasangan baru'])

with tab8:
    row = tabel.set_index('key').loc[key]
    c = st.columns(4)
    c[0].metric('Macro-F1', f"{row['Macro-F1']:.3f}", help=f"CI 95%: {row['CI 2,5%']:.3f}–{row['CI 97,5%']:.3f}")
    c[1].metric('Recall hoaks', f"{row['Recall hoaks']:.3f}")
    c[2].metric('Recall real', f"{row['Recall real']:.3f}")
    c[3].metric('Hoaks terlewat / alarm palsu', f"{row['Hoaks terlewat']} / {row['Alarm palsu']}")
    tampil = tabel.drop(columns='key').copy()
    tampil['Macro-F1 (95% CI)'] = [f"{a:.3f} ({b:.3f}–{c_:.3f})" for a, b, c_ in zip(tabel['Macro-F1'], tabel['CI 2,5%'], tabel['CI 97,5%'])]
    tampil['McNemar p vs final'] = ['–' if np.isnan(p) else ('< 0.001' if p < .001 else f'{p:.3f}') for p in tabel['McNemar p vs final']]
    tampil = tampil[['Input', 'Model', 'Macro-F1 (95% CI)', 'Recall hoaks', 'Recall real', 'Hoaks terlewat', 'Alarm palsu',
                     'McNemar p vs final', 'Naskah', 'Sama dgn arsip']]
    st.dataframe(tampil.style.format({'Recall hoaks': '{:.3f}', 'Recall real': '{:.3f}', 'Naskah': '{:.3f}'})
                 .apply(lambda r: ['background-color: #1f5fa8; color: white; font-weight: 600' if 'final' in r['Model'] else '' for _ in r], axis=1),
                 hide_index=True, use_container_width=True)
    sesuai = all(abs(round(a, 3) - b) < 5e-4 for a, b in zip(tabel['Macro-F1'], tabel['Naskah']))
    st.caption(f"Macro-F1 dihitung langsung dari checkpoint di app ini; {'semua sama dengan' if sesuai else 'ADA YANG BERBEDA dari'} "
               f"Tabel 8 naskah. Prediksi {'identik' if tabel['Sama dgn arsip'].all() else 'TIDAK identik'} dengan arsip eksperimen. "
               'CI = bootstrap persentil 5.000 resample (seed 42); McNemar eksak terhadap DL-B2 final pada pasangan yang sama.')
    st.download_button('Unduh Tabel 8 (CSV)', tabel.drop(columns='key').to_csv(index=False), 'tabel8_deploy.csv', 'text/csv')

with tabcm:
    yk, pk = Y[ELIG], PRED[key][ELIG]
    cm = confusion_matrix(yk, pk, labels=[0, 1])
    a, b, c_ = st.columns([1, 1, 1.3])
    a.pyplot(plot_cm(cm, f'{SPEC[key][3].split(" · ")[0]} ({SPEC[key][4]}) · deploy 241'))
    test_path = MODELS / ('unimodal/' + key if key.startswith('U-') else key) / 'test_predictions.csv'
    tp = read_csv(test_path)
    cm_t = confusion_matrix(tp.label_id.astype(int), tp.prediction_id.astype(int), labels=[0, 1])
    b.pyplot(plot_cm(cm_t, f'{SPEC[key][3].split(" · ")[0]} ({SPEC[key][4]}) · test grup 421'))
    c_.markdown(f"""
**Cara membaca** (baris = label aktual, kolom = prediksi)

| | Deploy 241 | Test grup 421 |
|---|---|---|
| Hoaks → hoaks (benar) | {cm[0,0]} | {cm_t[0,0]} |
| Hoaks → real (**hoaks terlewat**) | {cm[0,1]} | {cm_t[0,1]} |
| Real → hoaks (**alarm palsu**) | {cm[1,0]} | {cm_t[1,0]} |
| Real → real (benar) | {cm[1,1]} | {cm_t[1,1]} |

Pada pemeriksaan fakta, hoaks yang terlewat lebih merugikan daripada alarm palsu,
karena klaim palsu lolos tanpa ditinjau.
""")
    st.subheader('Semua model Tabel 8 · deploy 241')
    fig, axes = plt.subplots(2, 5, figsize=(16, 6.4))
    for ax, k in zip(axes.ravel(), keys):
        plot_cm(confusion_matrix(Y[ELIG], PRED[k][ELIG], labels=[0, 1]), f"{SPEC[k][3].split(' · ')[0]}\n{SPEC[k][4]}" + (' (final)' if k == FINAL else ''), ax, small=True)
    fig.tight_layout(); st.pyplot(fig)
    cms = pd.DataFrame([dict(model=SPEC[k][3], input=SPEC[k][4], **dict(zip(['hoaks→hoaks', 'hoaks→real', 'real→hoaks', 'real→real'],
                       confusion_matrix(Y[ELIG], PRED[k][ELIG], labels=[0, 1]).ravel().tolist()))) for k in keys])
    st.download_button('Unduh confusion matrix (CSV)', cms.to_csv(index=False), 'confusion_matrix_deploy.csv', 'text/csv')

with tabpair:
    view = REC[['id', 'title', 'label', 'metric_eligible']].copy()
    view['prob_hoaks'] = PROB[key]; view['prediksi'] = np.where(PRED[key] == 0, 'hoax', 'real')
    view['benar'] = view.prediksi.eq(view.label)
    f1, f2 = st.columns(2)
    hanya = f1.radio('Tampilkan', ['Lolos audit (241)', 'Semua (502)'], horizontal=True)
    filt = f2.radio('Hasil', ['Semua', 'Salah prediksi', 'Benar'], horizontal=True)
    v = view[ELIG] if hanya.startswith('Lolos') else view
    v = v[~v.benar] if filt == 'Salah prediksi' else (v[v.benar] if filt == 'Benar' else v)
    st.dataframe(v.style.format({'prob_hoaks': '{:.3f}'}), hide_index=True, use_container_width=True, height=260)
    if len(v):
        pid = st.selectbox('Lihat pasangan', v.id.tolist(), format_func=lambda i: f"{i} · {REC.set_index('id').loc[i, 'title'][:90]}")
        r = REC.set_index('id').loc[pid]; i = int(np.flatnonzero(REC.id.eq(pid))[0])
        g, t = st.columns([1, 1.4])
        img = DATA / str(r.get('image_path', ''))
        if str(r.get('image_path', '')).strip() and img.is_file(): g.image(str(img), use_container_width=True)
        else: g.caption('Gambar tidak disertakan pada versi demo publik (konten pihak ketiga).')
        t.markdown(f"**Judul:** {r.title}\n\n**Label:** `{r.label}` · lolos audit: `{r.metric_eligible}`")
        body = str(r.get('body', ''))
        if body.strip(): t.caption(body[:600] + ('…' if len(body) > 600 else ''))
        if str(r.get('ocr_clean', '')).strip(): t.caption('OCR: ' + str(r.ocr_clean)[:300])
        semua = pd.DataFrame([dict(model=SPEC[k][3], input=SPEC[k][4], prob_hoaks=float(PROB[k][i]),
                                   prediksi='hoax' if PRED[k][i] == 0 else 'real') for k in keys])
        t.dataframe(semua.style.format({'prob_hoaks': '{:.3f}'}), hide_index=True, use_container_width=True)

with tabnew:
    st.markdown('Inferensi pasangan baru (judul, isi opsional, gambar) memerlukan pipeline preprocessing lengkap: '
                'crop template, OCR EasyOCR, cosine CLIP, dan ekstraksi fitur IndoBERT/ResNet/EfficientNet. '
                'Pipeline tersebut ada di paket `IS794_UAS_v2` dan hanya tersedia untuk 6 model hybrid.')
    v2 = Path(os.environ.get('IS794_V2', APP.parents[1] / 'IS794_UAS_v2'))
    if key.startswith('U-'):
        st.info('Pilih salah satu model hybrid (DL-B1/DL-B2/DL-B3) di sidebar untuk inferensi pasangan baru.')
    elif not (v2 / 'pipeline' / 'deployment.py').is_file():
        st.info('Fitur ini tidak tersedia di demo ini karena pipeline preprocessing (EasyOCR, CLIP, IndoBERT) '
                'terlalu berat untuk dijalankan di sini. Untuk menjalankannya secara lokal, atur variabel '
                'lingkungan IS794_V2 ke folder paket IS794_UAS_v2.')
    else:
        title = st.text_input('Judul klaim')
        body = st.text_area('Isi artikel (opsional)')
        image = st.file_uploader('Gambar', type=['jpg', 'jpeg', 'png', 'webp', 'bmp'])
        if st.button('Jalankan inferensi', disabled=not title.strip() or image is None):
            if str(v2) not in sys.path: sys.path.insert(0, str(v2))
            from pipeline.deploy_final import registry_final_path
            from pipeline.deployment import UASPredictor

            @st.cache_resource(max_entries=1)
            def predictor(k, cfg_path):
                return UASPredictor(key=k, registry_path=Path(cfg_path), device='cpu')

            name = 'input' + Path(image.name).suffix.lower()
            inputs = pd.DataFrame([dict(id='baru', title=title, body=body, image_path=name, label='')])
            with st.spinner('Preprocessing (crop, OCR, CLIP) dan inferensi...'), TemporaryDirectory() as folder:
                (Path(folder) / name).write_bytes(image.getvalue())
                result, _ = predictor(key, str(registry_final_path())).predict(inputs, Path(folder))
            st.dataframe(result[[c for c in ['prediction', 'hoax_probability', 'ocr_status', 'status', 'error'] if c in result]], hide_index=True)
