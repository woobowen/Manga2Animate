#!/usr/bin/env python3
"""Offline integrity checks for this planning snapshot; no API or model execution."""
from pathlib import Path
import csv
import os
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
catalogue = read_json('planning/consistency_catalogue.json')
consistency = catalogue.get('checks', [])
exp_ids = unique_ids(experiments, 'experiments')
req_ids = unique_ids(requirements, 'requirements')
source_ids = unique_ids(sources, 'sources')
cons_ids = unique_ids(consistency, 'consistency')
expected_cards = {f'D{i:02d}' for i in range(7)} | {'J01', 'C01', 'C02', 'X01'} | {f'M{i:02d}' for i in range(1, 10)} | {f'S{i:02d}' for i in range(1, 7)}
expected_requirements = {f'{g}{i:02d}' for g, n in [('R',8),('E',17),('C',3),('D',3),('I',15)] for i in range(1,n+1)}
expected_consistency = {f'CONS-{g}{i:02d}' for g,n in [('V',6),('S',7),('T',7),('N',7),('A',4),('L',13)] for i in range(1,n+1)}
check(exp_ids == expected_cards, 'v2 must preserve 24 original cards and add only D05/D06')
check(req_ids == expected_requirements, 'v2 must contain 31 retained and 15 added requirements')
check(len(sources) == 13, 'v2 must contain 13 key primary sources')
check(cons_ids == expected_consistency, 'v2 must preserve all 44 consistency IDs')
check(sum(c.get('kind') == 'base_check' for c in consistency) == 31, 'expected 31 base checks')
check(sum(c.get('kind') == 'longitudinal_view' for c in consistency) == 13, 'expected 13 longitudinal views')
check(catalogue.get('benchmark_equivalence_claimed') is False, 'custom checklist must not claim benchmark equivalence')
check(catalogue.get('aggregate_error_counting') == 'unique_error_event_id_not_sum_of_check_tags', 'error de-duplication rule missing')
expected_settings = ['SINGLE_OUTPUT','MULTI_OUTPUT']
expected_scopes = ['WITHIN_OUTPUT','CROSS_OUTPUT_ADJACENT','CROSS_OUTPUT_LONG','WHOLE_STORY']
expected_nodes = ['EVAL-S','EVAL-M','EVAL-R']
expected_summary = ['PASS','PARTIAL','FAIL','UNKNOWN','NOT_TESTED','NOT_APPLICABLE']
expected_atomic = ['CORRECT','INCORRECT','UNKNOWN','NOT_REQUIRED']
for key, expected in [('generation_settings',expected_settings),('observation_scopes',expected_scopes),('evaluation_nodes',expected_nodes),('summary_statuses',expected_summary),('atomic_fact_verdicts',expected_atomic)]:
    check(catalogue.get(key) == expected, f'catalogue enum mismatch: {key}')
for item in consistency:
    check(item.get('legacy_id') == item.get('id','').removeprefix('CONS-'), f'{item.get("id")}: legacy mapping mismatch')
    check(set(item.get('source_ids',[])) <= source_ids, f'{item.get("id")}: unresolved sources')
    base_refs = set(item.get('related_base_checks',[]))
    check(base_refs <= {c['id'] for c in consistency if c.get('kind') == 'base_check'}, f'{item.get("id")}: invalid base references')
    if item.get('kind') == 'longitudinal_view':
        check(bool(base_refs), f'{item.get("id")}: longitudinal view has no base reference')
check(state.get('catalogue_counts') == {'consistency_checks':44,'base_checks':31,'longitudinal_views':13,'experiment_cards':26,'requirements':46,'sources':13}, 'state catalogue counts mismatch')
check(state.get('diagnosis_order') == expected_nodes, 'single/multi/reevaluation order mismatch')
check(upstream.get('commit') == '9f9d3d454c913f9e50eba9ba99b7d5b40e9c2999', 'unexpected upstream pin')
check(upstream.get('path') == 'upstream/Manga2Animate', 'unexpected submodule path')
check('https://github.com/annchenn/Manga2Animate.git' in (ROOT / '.gitmodules').read_text(encoding='utf-8'), 'submodule URL mismatch')

for card in experiments:
    check(set(card.get('source_ids', [])) <= source_ids, f'{card.get("id")}: unresolved source')
    check('预算' in card.get('fields', {}), f'{card.get("id")}: missing budget description')
    check('最小规模' in card.get('fields', {}), f'{card.get("id")}: missing minimum scale')

exp_doc = (ROOT / 'docs/EXPERIMENTS.zh-CN.md').read_text(encoding='utf-8')
document_ids = set(re.findall(r'^### ([A-Z]\d{2}) — ', exp_doc, re.M))
check(document_ids == exp_ids, 'experiment document and index differ')
req_doc = (ROOT / 'docs/REQUIREMENTS_AND_COLLABORATION.zh-CN.md').read_text(encoding='utf-8')
document_req_ids = set(re.findall(r'^\| ([A-Z]\d{2}) \|', req_doc, re.M))
check(document_req_ids == req_ids, 'requirements document and index differ')
source_doc = (ROOT / 'docs/SOURCES.md').read_text(encoding='utf-8')
check(set(re.findall(r'^## (SRC_[A-Z0-9_]+)$', source_doc, re.M)) == source_ids, 'source document and index differ')
cons_doc = (ROOT / 'docs/CONSISTENCY_CHECKLIST.zh-CN.md').read_text(encoding='utf-8')
check(set(re.findall(r'^\| (CONS-[VSTNAL]\d{2})（',cons_doc,re.M)) == cons_ids, 'checklist and machine index differ')
matrix_path = ROOT / 'templates/consistency_matrix.csv'
with matrix_path.open(newline='', encoding='utf-8') as handle:
    matrix = list(csv.DictReader(handle))
check(len(matrix)==44 and {r.get('check_id') for r in matrix} == cons_ids, 'matrix rows do not match 44 checks')
matrix_views = ['single_internal','single_story','multi_internal','multi_boundary','multi_long','multi_story']
status_cols = [p+v for p in ['baseline_','post_'] for v in matrix_views]
for row in matrix:
    check(all(row.get(col)=='NOT_TESTED' for col in status_cols), f'{row.get("check_id")}: blank matrix contains missing or fabricated result')
    for col in ['matrix_id','story_id','comparison_id','evaluation_contract_version','candidate_or_selected_output','configuration_refs','evidence_refs']:
        check(col in row, f'matrix context field missing: {col}')


def snapshot_files():
    """Main-repository snapshot files; the locked gitlink is checked separately."""
    upstream_path = upstream.get('path', 'upstream/Manga2Animate')
    for current, directories, names in os.walk(ROOT):
        directories[:] = [name for name in directories
                          if name not in {'.git', '__pycache__'}
                          and (Path(current) / name).relative_to(ROOT).as_posix() != upstream_path]
        for name in names:
            if name != '.git':
                yield Path(current) / name

def heading_anchors(text):
    anchors = set()
    for heading in re.findall(r'^#{1,6} (.+)$', text, re.M):
        cleaned = re.sub(r'[^\w\-\s]', '', heading.lower()).replace(' ', '-')
        anchors.add(cleaned)
    return anchors

for path in sorted(p for p in snapshot_files() if p.suffix == '.md'):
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
            check(anchor in heading_anchors(resolved.read_text(encoding='utf-8')), f'{path.relative_to(ROOT)}: missing anchor {target}')
    used = set(re.findall(r'SRC_[A-Z0-9_]+', text))
    check(used <= source_ids, f'{path.relative_to(ROOT)}: unknown sources {used - source_ids}')

for path in (p for p in snapshot_files() if p.suffix == '.json'):
    read_json(str(path.relative_to(ROOT)))

if state.get('phase') == 'PLANNING':
    check(state.get('experiment_execution_status') == 'NOT_RUN', 'planning snapshot claims executed experiments')
    check(state.get('current_turn_paid_generation') is False, 'paid generation unexpectedly enabled')
    check(state.get('current_turn_training') is False, 'training unexpectedly enabled')
    check(all(c.get('status') == 'NOT_RUN' and not c.get('results') for c in experiments), 'catalogue contains fabricated/completed results')
    check(not state.get('initial_wave_proposal', {}).get('selected_cards'), 'current snapshot should not schedule cards')
    handoff_scope = state.get('delivery_stage') == 'EXPERIMENTER_HANDOFF'
    check(state.get('constraints',{}).get('handoff_zip_in_current_scope') is handoff_scope, 'handoff ZIP scope does not match delivery stage')
    check(state.get('constraints',{}).get('dedicated_experimenter_prompt_in_current_scope') is handoff_scope, 'AI context scope does not match delivery stage')
    if handoff_scope:
        check(state.get('user_review_status') == 'APPROVED_BY_USER', 'handoff lacks approved plan status')
        for name in ['01_Experiment_Guide.zh-CN.md','02_AI_Context.zh-CN.md']:
            check((ROOT/'handoff'/name).is_file(), f'handoff document missing: {name}')

check(budget.get('current_turn_paid_execution_enabled') is False, 'example budget enables paid execution')
check(budget.get('max_total_amount') is None, 'unknown money budget filled as known')
check(budget.get('suggested_max_new_video_tasks') == state.get('initial_wave_proposal', {}).get('max_new_video_tasks'), 'wave count mismatch')
for path in ROOT.joinpath('templates').glob('*.json'):
    data = json.loads(path.read_text(encoding='utf-8'))
    check(data.get('kind') == 'blank_template_not_result', f'{path.name}: template/result ambiguity')
    if path.name in ['run_record.json','experiment_card.json']:
        check('generation_map_id' in data, f'{path.name}: missing generation map link')
check('generation_map_id' in read_json('templates/generation_map.json'), 'generation map lacks its own ID')
check(read_json('templates/run_record.json').get('verdict_allowed_values') == expected_atomic, 'fact verdict compatibility changed')
check(read_json('templates/consistency_observation.json').get('summary_status') == 'NOT_TESTED', 'observation template contains a result')

manifest_path = ROOT / 'planning/file_manifest.json'
if manifest_path.exists():
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    declared = {item['path'] for item in manifest['files']}
    actual = {p.relative_to(ROOT).as_posix() for p in snapshot_files() if p != manifest_path}
    check(declared == actual, 'file manifest paths differ from planning tree')
    for item in manifest['files']:
        path = ROOT / item['path']
        check(path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == item['sha256'], f'{item["path"]}: manifest hash mismatch')
        if path.exists():
            blob=path.read_bytes()
            check(hashlib.sha1(b'blob '+str(len(blob)).encode()+b'\0'+blob).hexdigest() == item.get('git_blob_sha1'), f'{item["path"]}: Git blob hash mismatch')
    check(manifest.get('gitlinks') == [{'path':'upstream/Manga2Animate','mode':'160000','sha':upstream.get('commit')}], 'manifest upstream gitlink mismatch')

summary = {'scope': 'offline_planning_integrity_only', 'experiment_cards': len(experiments),
           'requirements': len(requirements), 'sources': len(sources),
           'consistency_checks': len(consistency),
           'manifest_checked': manifest_path.exists(), 'errors': errors,
           'status': 'PASS' if not errors else 'FAIL',
           'not_verified': ['model performance', 'CPU/GPU runtime', 'paid API behavior', 'generated video quality', 'remote publication']}
print(json.dumps(summary, ensure_ascii=False, indent=2))
sys.exit(1 if errors else 0)
