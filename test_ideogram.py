import os
os.environ['HF_DATASETS_DISABLE_PROGRESS_BARS'] = '1'
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
from datasets import load_dataset
import time

print('ideogram-27k streaming test (skip 1500)...')
ds = load_dataset('bitmind/ideogram-27k', split='train', streaming=True)
t0 = time.time()
saved = 0
for i, s in enumerate(ds):
    if i < 1500:
        if i % 300 == 0:
            print(f'  skip {i}/1500...')
        continue
    print(f'  Item {i}: keys={list(s.keys())}')
    saved += 1
    if saved >= 5:
        break

print(f'Done in {time.time()-t0:.1f}s')
