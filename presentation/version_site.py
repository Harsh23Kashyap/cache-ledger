"""Serve the original design at the main URL; retain the newer application separately."""
from pathlib import Path
import sys,shutil,tempfile,tarfile,json,posixpath,re
root=Path(sys.argv[1]).resolve();archive=Path('presentation/original-site.tar.gz')
original=root/'original'
if not original.exists():
 if (root/'baseline/index.html').exists():shutil.copytree(root/'baseline',original)
 elif archive.exists():
  original.mkdir()
  with tarfile.open(archive) as tar:tar.extractall(original,filter='data')
 else:raise RuntimeError('No verified original site is available')
assert (original/'index.html').is_file()
with tempfile.TemporaryDirectory() as d:
 temp=Path(d)/'upgraded';shutil.copytree(root,temp)
 shutil.copytree(temp,root/'upgraded')
 for p in sorted(original.rglob('*')):
  if p.is_file():
   dest=root/p.relative_to(original);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
for p in root.rglob('index.html'):
 rel=str(p.relative_to(root).parent);back=posixpath.relpath('.',rel);new=posixpath.relpath('upgraded/',rel)
 nav=f'<nav aria-label="Website versions" style="padding:1rem;text-align:center;font:inherit"><a href="{back}/">Original version</a> · <a href="{new}/">Updated version</a></nav>'
 t=p.read_text();closings=list(re.finditer('</body>',t,flags=re.I));assert closings
 # Export tools can contain a quoted closing tag. Only insert at the document's final one.
 closing=closings[-1];t=t[:closing.start()]+nav+t[closing.start():];p.write_text(t)
(root/'website-versions.json').write_text(json.dumps({'default':'original','original':'./','original_alias':'original/','updated':'upgraded/','scope':'Presentation routing only; original research records are retained.'},indent=2)+'\n')
print('Original design is the default; updated application retained at upgraded/.')
