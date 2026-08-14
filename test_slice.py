import os
os.environ['HF_DATASETS_DISABLE_PROGRESS_BARS'] = '1'
from datasets import load_dataset

print('Testing slice train[4982:4992]...')
ds = load_dataset('OpenRL/DeepFakeFace', split='train[4982:4992]', streaming=True)
for i, s in enumerate(ds):
    print(f'  item {i}: keys={list(s.keys())}')
print('Done - slice works!')
