"""Build the contract review; preserve every baseline file."""
import base64
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'site-v2'

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def originals():
    seals = json.loads((ROOT / 'ui-src/original-seals.json').read_text())
    for name, sha in seals['files'].items():
        assert digest(ROOT / name) == sha, name
    return seals

def main():
    seals = originals()
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir()
    # Compile the unchanged original in isolation; never rewrite its tracked data.
    with tempfile.TemporaryDirectory() as directory:
        temp = Path(directory)
        for name in seals['files']:
            p = temp / name
            p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, p)
        subprocess.run(['python3', str(temp / 'website/build.py')], check=True)
        shutil.copytree(temp / 'website/dist', OUT / 'original')
    shutil.copytree(ROOT / 'website/assets', OUT / 'assets')
    index={'site':json.loads((OUT/'original/site.json').read_text()),'world_sha256':{p.stem:digest(p) for p in sorted((OUT/'original/worlds').glob('*.json'))}}
    (OUT/'review-index.json').write_text(json.dumps(index,separators=(',',':'))+'\n')
    for name in ['review.mjs', 'review-model.mjs']:
        shutil.copyfile(ROOT / 'ui-src' / name, OUT / name)
    editor = (ROOT / 'website/editor.html').read_text()
    editor = editor.replace('let fs = parseFloat(localStorage.getItem("ui-font-scale") || "1");', 'const uiStore={getItem(k){try{return localStorage.getItem(k)}catch{return null}},setItem(k,v){try{localStorage.setItem(k,v)}catch{}}};\n let fs=parseFloat(uiStore.getItem("ui-font-scale")||"1");')
    editor = editor.replace('localStorage.setItem("ui-font-scale", fs)', 'uiStore.setItem("ui-font-scale", fs)').replace('localStorage.getItem("ui-toolbar-pos")', 'uiStore.getItem("ui-toolbar-pos")').replace('localStorage.setItem("ui-toolbar-pos", JSON.stringify(pos))', 'uiStore.setItem("ui-toolbar-pos", JSON.stringify(pos))')
    editor = editor.replace('    const html =\n', '    const staticContent=content.cloneNode(true);\n    staticContent.querySelectorAll("button,input,select,textarea,script").forEach(el=>el.remove());\n    const html =\n', 1).replace('      content.innerHTML +\n', '      staticContent.innerHTML +\n', 1)
    source = (ROOT / 'ui-src/template.html').read_text()
    replacements = {'CSS':(ROOT / 'ui-src/review.css').read_text(), 'EDITOR':editor, 'DATA_SHA':digest(OUT / 'review-index.json'), 'APP_SRI':'sha256-' + base64.b64encode(hashlib.sha256((OUT / 'review.mjs').read_bytes()).digest()).decode()}
    for key, value in replacements.items():
        source = source.replace('{{'+key+'}}', value)
    assert '{{' not in source
    (OUT / 'index.html').write_text(source)
    manifest = {str(p.relative_to(OUT)):digest(p) for p in sorted(OUT.rglob('*')) if p.is_file()}
    (OUT / 'release-manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    originals()
    print(json.dumps({'original_files_unchanged':len(seals['files']), 'runtime_files':len(manifest)+1}))

if __name__ == '__main__':
    main()
