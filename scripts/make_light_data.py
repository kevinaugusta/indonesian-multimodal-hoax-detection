"""Build the public demo data (no full article text, no images, no URLs) from the full deploy data.

Usage:  python scripts/make_light_data.py <full_data_dir> <models_dir> <out_dir>

Output (what the Hugging Face Space ships):
  deploy_fitur.npz          frozen encoder features used by the models + precomputed BiLSTM token ids
  deploy_records.csv        id, title, label, metric_eligible, clip_cosine, short OCR snippet
  arsip_prediksi_deploy.csv archived experiment predictions (for the "identical to archive" check)
Tokenisation below is copied verbatim from app/app.py so the BiLSTM inputs are identical.
"""
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = ['resnet18_cropped', 'efficientnet_b0_cropped', 'clean_ocr', 'title_ocr']   # what app.py reads
VOCABS = {'R2_title_body_OCR': 'clean_ocr', 'R2_title_OCR': 'title_ocr'}               # vocabulary -> text mode


def words(value):
    return re.findall(r'\w+|[^\w\s]', str(value).casefold())


def sequence(base, ocr, max_tokens=256):
    primary, secondary = words(base), words(ocr)
    reserved = min(len(secondary), 96, max_tokens)
    return primary[:max_tokens - reserved] + secondary[:reserved] or ['<UNK>']


def text_rows(frame, mode):
    base = frame.title_clean if mode == 'title_ocr' else frame.text_clean_base
    return [sequence(b, o) for b, o in zip(base, frame.ocr_clean)]


def main(src, models, out):
    src, models, out = Path(src), Path(models), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rec = pd.read_csv(src / 'deploy_records.csv', dtype={'id': str}, keep_default_na=False)
    z = np.load(src / 'deploy_fitur.npz')
    assert z['ids'].tolist() == rec.id.tolist()
    arrays = {'ids': z['ids'], **{k: z[k] for k in FEATURES}}
    for name, mode in VOCABS.items():
        voc = json.loads((models / name / 'vocabulary.json').read_text(encoding='utf-8'))
        rows = [[voc.get(w, 1) for w in row] for row in text_rows(rec, mode)]
        arrays[f'tok_{name}_flat'] = np.concatenate([np.asarray(r, dtype=np.int32) for r in rows])
        arrays[f'tok_{name}_offsets'] = np.cumsum([0] + [len(r) for r in rows]).astype(np.int64)
    np.savez_compressed(out / 'deploy_fitur.npz', **arrays)
    light = rec[['id', 'title', 'label', 'metric_eligible', 'clip_cosine']].copy()
    light['ocr_clean'] = rec.ocr_clean.str.slice(0, 150)
    light.to_csv(out / 'deploy_records.csv', index=False)
    shutil.copy2(src / 'arsip_prediksi_deploy.csv', out / 'arsip_prediksi_deploy.csv')
    for f in sorted(out.iterdir()):
        print(f'{f.name:28s} {f.stat().st_size / 1e6:6.2f} MB')


if __name__ == '__main__':
    main(*sys.argv[1:4])
