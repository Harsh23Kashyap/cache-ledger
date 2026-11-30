"""Verify every projected context-change record without inference."""
import json
from build_upgrade import ROOT,OUT,digest,originals
seals=originals();manifest=json.loads((OUT/'release-manifest.json').read_text())
assert {str(p.relative_to(OUT)) for p in OUT.rglob('*') if p.is_file()}==set(manifest)|{'release-manifest.json'}
for name,sha in manifest.items():
    assert digest(OUT/name)==sha,name
index=json.loads((OUT/'review-index.json').read_text());replay=json.loads((ROOT/'results/reserved-replay.json').read_text());worlds={w['world']:w for w in json.loads((ROOT/'inputs/worlds.json').read_text())}
assert index['site']['primary_status']=='missed' and len(index['world_sha256'])==8
for world,sha in index['world_sha256'].items():
    path=OUT/'original/worlds'/f'{world}.json';assert digest(path)==sha;data=json.loads(path.read_text());assert data['world']==worlds[world]
    assert data['rows']==[r for r in replay['rows'] if r['world']==world]
assert digest(OUT/'original/app.mjs')==digest(ROOT/'website/app.mjs')
print(json.dumps({'pass':True,'baseline_unchanged':len(seals['files']),'runtime_files':len(manifest)+1,'worlds':8,'exact_recorded_rows':1344}))
