"""CPU/static release checks; no raw datasets or trained weights required."""
import ast
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    errors = []
    count = 0
    imports = set()
    prohibited = {'.pt', '.pth', '.ckpt', '.pkl', '.pickle', '.npy', '.npz', '.csv', '.jsonl', '.log', '.zip', '.gz'}
    for p in ROOT.rglob('*'):
        if not p.is_file() or any(part in ('.git', '.venv', '__pycache__') for part in p.relative_to(ROOT).parts):
            continue
        if p.suffix in prohibited:
            errors.append('Non-source artifact: ' + p.relative_to(ROOT).as_posix())
        if p.suffix == '.py':
            count += 1
            try:
                text = p.read_text(encoding='utf-8-sig')
                tree = ast.parse(text, filename=str(p))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        imports.update(a.name.split('.')[0] for a in node.names)
                    elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                        imports.add(node.module.split('.')[0])
                if p != Path(__file__).resolve() and re.search(r'(?:/home/[^/\s]+/|[A-Za-z]:[\\/]Users[\\/])', text):
                    errors.append('Machine-specific user path: ' + p.relative_to(ROOT).as_posix())
                if re.search(r'(?:hf_[A-Za-z0-9]{25,}|sk-[A-Za-z0-9]{30,}|-----BEGIN (?:RSA |OPENSSH )?PRIVATE KEY-----)', text):
                    errors.append('Credential-like literal: ' + p.relative_to(ROOT).as_posix())
            except (SyntaxError, UnicodeError) as exc:
                errors.append(str(exc))
        elif p.suffix == '.json':
            try:
                json.loads(p.read_text(encoding='utf-8-sig'))
            except (ValueError, UnicodeError) as exc:
                errors.append(str(exc))
    manifest = json.loads((ROOT / 'docs/SOURCE_MANIFEST.json').read_text(encoding='utf8'))
    for record in manifest:
        if not (ROOT / record['destination']).is_file():
            errors.append('Inventory file missing: ' + record['destination'])
    script_names = {p.stem for p in (ROOT / 'scripts').glob('*.py')}
    local_names = script_names | {p.stem for p in ROOT.glob('*.py')} | {p.stem for p in (ROOT / 'tools/direct_eval/vendor').glob('*.py')} | {'libcity', 'evaluate'}
    external = imports - set(sys.stdlib_module_names) - local_names
    report = dict(python_files=count, copied_source_files=len(manifest), external_import_roots=sorted(external), errors=errors,
                  real_data_inference_tested=False, cuda_training_tested=False)
    print(json.dumps(report, indent=2))
    if errors:
        raise SystemExit(1)
    print('PASS syntax, JSON, source inventory and source-only/credential-literal checks.')


if __name__ == '__main__':
    main()
