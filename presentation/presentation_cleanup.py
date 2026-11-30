"""Remove development credits from published HTML without modifying research records."""
import argparse,hashlib,html,json,posixpath,re
from pathlib import Path
from html.parser import HTMLParser
CREDIT=re.compile(r'\b(?:codex|claude)(?:[-\s]+assist(?:ance|ed)|\s+(?:help|support))|\b(?:AI|artificial intelligence)[-\s]+assist(?:ance|ed)\b|\b(?:built|developed|implemented|created|generated|written|prepared|produced)\s+(?:with|using|by)\s+(?:codex|claude|AI)\b',re.I)
BOILER=re.compile(r'Independent work by Harsh Kashyap|No author or institution endorsement|Original records and application preserved',re.I)
DESIGN=re.compile(r'Unslop guidance by Damir Sokolovsky',re.I)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
class TextCleaner(HTMLParser):
 def __init__(self,source):
  super().__init__(convert_charrefs=False);self.source=source;self.lines=[0];self.edits=[];self.stack=[]
  for m in re.finditer('\n',source):self.lines.append(m.end())
 def handle_starttag(self,tag,attrs):
  if tag not in ['area','base','br','col','embed','hr','img','input','link','meta','param','source','track','wbr']:self.stack.append(tag)
 def handle_endtag(self,tag):
  if tag in self.stack:self.stack=self.stack[:len(self.stack)-1-self.stack[::-1].index(tag)]
 def handle_data(self,data):
  if any(t in self.stack for t in ['script','style','blockquote','pre','code']):return
  if CREDIT.search(data):
   line,col=self.getpos();start=self.lines[line-1]+col
   # A byline/credit text node only. Research names without an authorship phrase are retained.
   self.edits.append((start,start+len(data),''))
 def clean(self):
  self.feed(self.source);s=self.source
  for a,b,v in sorted(self.edits,reverse=True):s=s[:a]+v+s[b:]
  return s

def main():
 parser=argparse.ArgumentParser();parser.add_argument('site');args=parser.parse_args();root=Path(args.site).resolve();assert (root/'index.html').is_file()
 before={str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file()}
 changed=[];credits=False
 for p in sorted(root.rglob('*.html')):
  old=p.read_text();rel=str(p.relative_to(root));local_credit=bool(DESIGN.search(old) or 'Damir Sokolovsky' in old or 'CC BY 4.0' in old and 'Unslop' in old);credits|=local_credit
  credit_href=posixpath.relpath('credits.html',str(p.relative_to(root).parent))
  def footer(m):
   block=m.group(0)
   if not (CREDIT.search(block) or BOILER.search(block) or DESIGN.search(block) or 'Damir Sokolovsky' in block):return block
   links=[]
   for a in re.findall(r'<a\b[^>]*>.*?</a>',block,re.I|re.S):
    label=re.sub('<[^>]+>','',a)
    if re.search(r'source|repository|original|code|evidence|research',label,re.I) and not re.search('unslop|damir',a,re.I):links.append(a)
   if local_credit:links.append(f'<a href="{html.escape(credit_href)}">Credits</a>')
   return '<footer>'+' · '.join(dict.fromkeys(links))+'</footer>' if links else ''
  new=re.sub(r'<footer\b[^>]*>.*?</footer>',footer,old,flags=re.I|re.S)
  new=TextCleaner(new).clean()
  if new!=old:
   p.write_text(new);changed.append({'path':rel,'before':before[rel],'after':sha(p)})
 if credits:
  (root/'credits.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Credits</title><body><main><h1>Third-party credits</h1><p>Design guidance: Unslop by Damir Sokolovsky, used under <a href="https://creativecommons.org/licenses/by/4.0/">Creative Commons Attribution 4.0</a>. Presentation adapted for this project. <a href="https://github.com/heydamir/unslop">Source</a>.</p><p>Other notices and font licenses remain in the project repository and preserved assets.</p><p><a href="./">Return to the application</a></p></main></body></html>\n')
 # Refresh only publication file inventories. Scientific JSON/records stay byte-identical.
 manifests=[]
 for p in sorted(root.rglob('*manifest*.json'),key=lambda p:len(p.parts),reverse=True):
  try:d=json.loads(p.read_text())
  except (ValueError,UnicodeDecodeError):continue
  target=d.get('files') if isinstance(d,dict) and isinstance(d.get('files'),dict) else d
  if not isinstance(target,dict) or not target:continue
  if not all(isinstance(v,str) and re.fullmatch('[0-9a-f]{64}',v) and (p.parent/k).is_file() for k,v in target.items()):continue
  if not any(k.endswith('.html') for k in target):continue
  altered=False
  for k,v in list(target.items()):
   newsha=sha(p.parent/k)
   if newsha!=v:target[k]=newsha;altered=True
  if p.parent==root and credits:target['credits.html']=sha(root/'credits.html');altered=True
  if altered:p.write_text(json.dumps(d,indent=2)+'\n');manifests.append(str(p.relative_to(root)))
 after={str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file()}
 allowed={x['path'] for x in changed}|set(manifests)
 assert all(after[k]==v or k in allowed for k,v in before.items())
 for p in root.rglob('*.html'):
  if p.name=='credits.html':continue
  q=TextCleaner(p.read_text());q.feed(q.source);assert not q.edits, str(p)
  assert not any(CREDIT.search(m.group(0)) or DESIGN.search(m.group(0)) or BOILER.search(m.group(0)) for m in re.finditer(r'<footer\b[^>]*>.*?</footer>',p.read_text(),re.I|re.S)),str(p)
 receipt={'schema':'presentation-cleanup/v1','html_changes':changed,'publication_manifests_refreshed':manifests,'credits_page':credits,'unchanged_existing_files':sum(after[k]==v for k,v in before.items()),'research_and_other_existing_files_unchanged':True,'scope':'Development credits removed; research/model terminology and source archives preserved.'}
 (root/'presentation-cleanup.json').write_text(json.dumps(receipt,indent=2)+'\n')
 final={str(p.relative_to(root)):sha(p) for p in sorted(root.rglob('*')) if p.is_file() and p.name!='presentation-manifest.json'}
 (root/'presentation-manifest.json').write_text(json.dumps(final,indent=2)+'\n')
 print(json.dumps({'html_changed':len(changed),'published_files':len(final)+1,'credits_page':credits,'unchanged_existing_files':receipt['unchanged_existing_files']}))
if __name__=='__main__':main()
