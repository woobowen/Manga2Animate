"""Create a fresh local blind package from released clips. Never overwrites a round."""
import csv
import hashlib
import json
import secrets
import shutil
from pathlib import Path

B=Path(__file__).resolve().parents[1]
SETS={'lovehina':('W02',['111','211','321','331']),
      'kick':('W03',['111','113','313','321']),
      'elf3':('W04',['111','221','223','233'])}

def build(folder):
    for story,(wave,codes) in SETS.items():
        base=B/'media'/wave
        files=[next((base/'compare').glob(f'path_{c}__*.mp4')) for c in codes]
        if story!='lovehina':
            pick=json.loads((B/'records/R07'/story/'media.json').read_text())['whole_pick']
            files.append(next(base.glob('*whole_'+pick[-2:]+'__*.mp4')))
        secrets.SystemRandom().shuffle(files)
        out=folder/story
        share=out/'share'
        share.mkdir(parents=True,exist_ok=False)
        key={}
        for i,p in enumerate(files,1):
            label=f'{story}_Q{i}'
            dst=share/(label+'.mp4')
            shutil.copyfile(p,dst)
            key[label]={'source':str(p.relative_to(B).as_posix()),'sha256':hashlib.sha256(dst.read_bytes()).hexdigest()}
        (out/'KEY_do_not_share.json').write_text(json.dumps(dict(story=story,key=key),indent=2),encoding='utf8')
        with (share/'ratings.csv').open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.writer(f)
            w.writerow('rater_id video order_position fidelity quality coherence overall rank defects_noted'.split())
            ids=list(key)
            for i in range(12):
                j=i%len(ids)
                for k,label in enumerate(ids[j:]+ids[:j],1):
                    w.writerow([f'P{i+1:02}',label,k]+['']*6)
if __name__=='__main__':
    root=B.parent/'private_data'/'questionnaire_v2'/secrets.token_hex(5)
    build(root)
    print(root)
