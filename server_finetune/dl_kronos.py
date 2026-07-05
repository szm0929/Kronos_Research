from huggingface_hub import snapshot_download
import os
repos=["NeoQuasar/Kronos-Tokenizer-2k","NeoQuasar/Kronos-Tokenizer-base","NeoQuasar/Kronos-mini","NeoQuasar/Kronos-small","NeoQuasar/Kronos-base"]
os.makedirs("hfmodels",exist_ok=True)
for r in repos:
    p=snapshot_download(repo_id=r, local_dir=os.path.join("hfmodels",r.split("/")[-1]))
    print("OK",r,p,flush=True)
