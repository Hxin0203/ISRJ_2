from __future__ import annotations

import subprocess
import unicodedata

from common import HANDOFF, OUT, ROOT, STATE, now, read, replace, sha, write

BRANCH = 'codex/hybrid-seed17-pipeline-20261125'
REMOTE_URL = 'https://github.com/Hxin0203/ISRJ_2.git'
EVIDENCE = ROOT / 'evidence/outputs/rev_supp_local_20261207'
SYNC = OUT / 'GATE_1_GITHUB_SYNC.json'


def git(*arguments):
    return subprocess.check_output(['git', *arguments], cwd=ROOT, encoding='utf-8', errors='replace',
                                   stderr=subprocess.STDOUT, timeout=90).strip()


def remote_head():
    return git('ls-remote', '--exit-code', 'paper2', f'refs/heads/{BRANCH}').split()[0]


def verified_evidence():
    paths = []
    gate = OUT / 'GATE_1_REPORT.md'
    contents = gate.read_text(encoding='utf-8')
    if any(unicodedata.category(char) == 'Cf' or char == '\u3000' for char in contents):
        raise ValueError('Unexpected invisible Unicode in Gate 1 report')
    report = EVIDENCE / gate.name
    replace(report, lambda file: file.write(contents))
    paths.append(report)
    # Keep the snapshot compact and omit frozen tensors, parent records, subprocess arguments and full logs.
    ledger = {}
    for task in read(STATE)['tasks']:
        if task['wave'] > 1:
            continue
        receipt = ROOT / task['result_receipt'] if task.get('result_receipt') else None
        if not receipt or not receipt.is_file():
            ledger[task['id']] = dict(status=task['status'])
            continue
        record = read(receipt)
        ledger[task['id']] = dict(status=record['state'], receipt_sha256=sha(receipt),
                                  output_sha256=record['output_sha256'], completed_utc=record['completed_utc'],
                                  key_metrics=record['key_metrics'], deferred_subitems=record['deferred_subitems'])
    summary = EVIDENCE / 'GATE_1_EVIDENCE.json'
    write(summary, dict(created_utc=now(), report_sha256=sha(report), work_packages=ledger))
    paths.append(summary)
    return paths


def deliver():
    if SYNC.is_file() and read(SYNC).get('status') == 'REMOTE_VERIFIED':
        return
    try:
        paths = [*verified_evidence(), STATE, HANDOFF / 'PROGRESS_LOG.md']
        exact = [path.relative_to(ROOT).as_posix() for path in paths]
        if git('branch', '--show-current') != BRANCH or git('remote', 'get-url', '--push', 'paper2') != REMOTE_URL:
            raise RuntimeError('The current branch or paper2 push URL differs from the handoff')
        if git('diff', '--cached', '--name-only'):
            raise RuntimeError('The Git index contains staged changes')
        here, upstream = git('rev-parse', 'HEAD'), remote_head()
        if here != upstream:
            raise RuntimeError('The current HEAD differs from the corresponding paper2 branch')
        git('add', '--', *exact)
        git('commit', '--only', '-m', 'Record local ReCoVP supplement Gate 1 results', '--', *exact)
        commit = git('rev-parse', 'HEAD')
        git('push', 'paper2', f'{commit}:refs/heads/{BRANCH}')
        if remote_head() != commit:
            raise RuntimeError('paper2 did not return the Gate 1 commit SHA')
        write(SYNC, dict(status='REMOTE_VERIFIED', remote='paper2', branch=BRANCH, commit=commit, verified_utc=now()))
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        write(SYNC, dict(status='NEEDS_REVIEW', timestamp_utc=now(), reason=str(error)))
