"""Read-only checks for Python syntax, unwanted artifacts and obvious secret material."""
import ast
import json
import re
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    issues = []; count = 0
    banned = {'.pt','.pth','.onnx','.rknn','.data','.so','.dll','.exe','.pyc','.docx','.pdf','.zip','.gz'}
    private_path = re.compile(r'(?:[CD]:[\\/]+Users[\\/]+[^\s"\']+|/home/(?:cat|wjf)(?:/|\b)|192\.168\.110\.17)')
    secret = re.compile(r'-----BEGIN (?:OPENSSH |RSA |EC )?PRIVATE KEY-----|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[A-Z0-9]{16}|(?i:password|passwd|ssh_password|api_key|access_token)\s*[:=]\s*[\"\x27][^\"\x27\n]{1,}[\"\x27]')
    for p in sorted(root.rglob('*')):
        if not p.is_file(): continue
        if '.git' in p.relative_to(root).parts: continue
        rel = p.relative_to(root).as_posix(); count += 1
        if p.suffix.lower() in banned or p.stat().st_size > 5_000_000 or 'node_modules' in p.parts:
            issues.append({'file':rel,'issue':'excluded artifact or oversized file'})
            continue
        try: text = p.read_text(encoding='utf-8-sig')
        except UnicodeDecodeError:
            issues.append({'file':rel,'issue':'unexpected non-text file'}); continue
        if p.suffix == '.py': ast.parse(text, filename=rel)
        if secret.search(text): issues.append({'file':rel,'issue':'credential pattern'})
        # Do not scan the scanner's own regex definition as a private installation.
        if p != Path(__file__).resolve() and private_path.search(text):
            issues.append({'file':rel,'issue':'private machine path/address'})
    print(json.dumps({'files':count,'issues':issues,'python_syntax':'pass'},ensure_ascii=False,indent=2))
    if issues: raise SystemExit(1)


if __name__ == '__main__': main()
