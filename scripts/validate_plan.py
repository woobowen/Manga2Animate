#!/usr/bin/env python3
"""Offline integrity checks for this planning snapshot; no API or model execution."""
from pathlib import Path
import hashlib
import json
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
errors = []

def check(condition, message):
    if not condition:
        errors.append(message)

def read_json(path):
    try:
        return json.loads((ROOT / path).read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        errors.append(f'{path}: {exc}')
        return {}

def unique_ids(items, label):
    ids = [item.get('id') for item in items]
    check(None not in ids, f'{label}: missing id')
    check(len(ids) == len(set(ids)), f'{label}: duplicate id')
    return set(ids)

state = read_json('planning/project_state.json')
experiments = read_json('planning/experiments.json').get('cards', [])
requirements = read_json('planning/requirements.json').get('requirements', [])
sources = read_json('planning/source_manifest.json').get('sources', [])
upstream = read_json('planning/upstream.lock.json')
budget = read_json('configs/pilot_budget.example.json')
exp_ids = unique_ids(experiments, 'experiments')
req_ids = unique_ids(requirements, 'requirements')
source_ids = unique_ids(sources, 'sources')
check(len(experiments) == 24, 'snapshot catalogue must contain 24 cards')
check(len(requirements) == 31, 'snapshot must contain 31 requirements')
check(len(sources) == 11, 'snapshot must contain 11 primary sources')
check(upstream.get('commit') == '9f9d3d454c913f9e50eba9ba99b7d5b40e9c2999', 'unexpected upstream pin')
check(upstream.get('path') == 'upstream/Manga2Animate', 'unexpected submodule path')
check('https://github.com/annchenn/Manga2Animate.git' in (ROOT / '.gitmodules').read_text(), 'submodule URL mismatch')

for card in experiments:
    check(set(card.get('source_ids', [])) <= source_ids, f'{card.get("id")}: unresolved source')
    check('预算' in card.get('fields', {}), f'{card.get("id")}: missing budget description')
    check('最小规模' in card.get('fields', {}), f'{card.get("id")}: missing minimum scale')

exp_doc = (ROOT / 'docs/EXPERIMENTS.zh-CN.md').read_text()
document_ids = set(re.findall(r'^### ([A-Z]\d{2}) — ', exp_doc, re.M))
check(document_ids == exp_ids, 'experiment document and index differ')
req_doc = (ROOT / 'docs/REQUIREMENTS_AND_COLLABORATION.zh-CN.md').read_text()
document_req_ids = set(re.findall(r'^\| ([A-Z]\d{2}) \|', req_doc, re.M))
check(document_req_ids == req_ids, 'requirements document and index differ')

def heading_anchors(text):
    anchors = set()
    for heading in re.findall(r'^#{1,6} (.+)$', text, re.M):
        cleaned = re.sub(r'[^\w\-\s]', '', heading.lower()).replace(' ', '-')
        anchors.add(cleaned)
    return anchors

for path in sorted(ROOT.rglob('*.md')):
    text = path.read_text(encoding='utf-8')
    # Relative Markdown links are publication dependencies. External source URLs
    # are checked separately in the human source review, without network here.
    for target in re.findall(r'\[[^\]]*\]\(([^\s)]+)\)', text):
        if re.match(r'[a-z]+:', target):
            continue
        target_path, _, anchor = target.partition('#')
        resolved = (path.parent / target_path).resolve() if target_path else path
        check(resolved.exists(), f'{path.relative_to(ROOT)}: missing link {target}')
        if resolved.exists() and anchor and resolved.suffix == '.md':
            check(anchor in heading_anchors(resolved.read_text()), f'{path.relative_to(ROOT)}: missing anchor {target}')
    used = set(re.findall(r'SRC_[A-Z0-9_]+', text))
    check(used <= source_ids, f'{path.relative_to(ROOT)}: unknown sources {used - source_ids}')

for path in ROOT.rglob('*.json'):
    read_json(str(path.relative_to(ROOT)))

if state.get('phase') == 'PLANNING':
    check(state.get('experiment_execution_status') == 'NOT_RUN', 'planning snapshot claims executed experiments')
    check(state.get('current_turn_paid_generation') is False, 'paid generation unexpectedly enabled')
    check(state.get('current_turn_training') is False, 'training unexpectedly enabled')
    check(all(c.get('status') == 'NOT_RUN' and not c.get('results') for c in experiments), 'catalogue contains fabricated/completed results')
    check(not state.get('initial_wave_proposal', {}).get('selected_cards'), 'current snapshot should not schedule cards')

check(budget.get('current_turn_paid_execution_enabled') is False, 'example budget enables paid execution')
check(budget.get('max_total_amount') is None, 'unknown money budget filled as known')
check(budget.get('suggested_max_new_video_tasks') == state.get('initial_wave_proposal', {}).get('max_new_video_tasks'), 'wave count mismatch')
for path in ROOT.joinpath('templates').glob('*.json'):
    data = json.loads(path.read_text())
    check(data.get('kind') == 'blank_template_not_result', f'{path.name}: template/result ambiguity')

manifest_path = ROOT / 'planning/file_manifest.json'
if manifest_path.exists():
    manifest = json.loads(manifest_path.read_text())
    declared = {item['path'] for item in manifest['files']}
    actual = {str(p.relative_to(ROOT)) for p in ROOT.rglob('*') if p.is_file() and '.git' not in p.relative_to(ROOT).parts and p != manifest_path and '__pycache__' not in p.parts}
    check(declared == actual, 'file manifest paths differ from planning tree')
    for item in manifest['files']:
        path = ROOT / item['path']
        check(path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == item['sha256'], f'{item["path"]}: manifest hash mismatch')

summary = {'scope': 'offline_planning_integrity_only', 'experiment_cards': len(experiments),
           'requirements': len(requirements), 'sources': len(sources),
           'manifest_checked': manifest_path.exists(), 'errors': errors,
           'status': 'PASS' if not errors else 'FAIL',
           'not_verified': ['model performance', 'CPU/GPU runtime', 'paid API behavior', 'generated video quality', 'remote publication']}
print(json.dumps(summary, ensure_ascii=False, indent=2))
sys.exit(1 if errors else 0)
