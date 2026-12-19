"""Check executable inline scripts after all HTML presentation transforms."""
from html.parser import HTMLParser
from pathlib import Path
import subprocess
import sys


class Scripts(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=False)
        self.active = None
        self.scripts = []

    def handle_starttag(self, tag, attrs):
        if tag == 'script':
            attrs = dict(attrs)
            executable = attrs.get('type', '').lower() in ('', 'module', 'text/javascript', 'application/javascript')
            self.active = [] if executable and not attrs.get('src') else None

    def handle_data(self, data):
        if self.active is not None:
            self.active.append(data)

    def handle_endtag(self, tag):
        if tag == 'script' and self.active is not None:
            self.scripts.append(''.join(self.active))
            self.active = None


def main():
    count = 0
    for page in sorted(Path(sys.argv[1]).rglob('*.html')):
        parser = Scripts()
        parser.feed(page.read_text())
        for index, script in enumerate(parser.scripts, 1):
            result = subprocess.run(['node', '--input-type=module', '--check'], input=script, text=True, capture_output=True)
            if result.returncode:
                raise SystemExit(f'{page}: inline script {index}\n{result.stderr}')
            count += 1
    print(f'Parsed {count} executable inline scripts after presentation transforms')


if __name__ == '__main__':
    main()
