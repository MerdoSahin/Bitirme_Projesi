import os
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
from huggingface_hub import list_repo_files
files = list(list_repo_files("bitmind/ideogram-27k", repo_type="dataset"))
for f in sorted(files)[:30]:
    print(f)
