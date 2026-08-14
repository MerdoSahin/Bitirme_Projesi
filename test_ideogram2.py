import os
os.environ['HF_DATASETS_DISABLE_PROGRESS_BARS'] = '1'
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
from datasets import load_dataset
import time

print('Test 1: skip=0, 5 item...')
t0 = time.time()
ds = load_dataset('bitmind/ideogram-27k', split='train', streaming=True)
print(f'  Dataset olusturuldu ({time.time()-t0:.1f}s)')
for i, s in enumerate(ds):
    print(f'  Item {i}: keys={list(s.keys())}')
    if i >= 4:
        break
print(f'Done {time.time()-t0:.1f}s')
