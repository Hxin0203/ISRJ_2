"""Pure scheduling predicates for the user-authorized December 1 resume."""


def priority_blockers(jobs, task_states):
    """Yield to ready submission GPU work, but not to unmet dependencies."""
    blockers = {}
    for job in jobs:
        if not job['gpu']:
            continue
        state = task_states.get(job['id'], {}).get('state', 'MISSING')
        if state in {'COMPLETED_VERIFIED', 'ARCHIVED_USER_SCOPE', 'RUNNING'}:
            continue
        if state == 'WAITING_DEPENDENCIES' and any(
            task_states.get(dep, {}).get('state') != 'COMPLETED_VERIFIED'
            for dep in job['deps']
        ):
            continue
        blockers[job['id']] = state
    return blockers


def process_roots(matches):
    """A Windows venv launcher and its Python child are one logical worker."""
    pids = {row['pid'] for row in matches}
    return [row for row in matches if row.get('ppid') not in pids]
