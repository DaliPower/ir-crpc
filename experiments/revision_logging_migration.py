"""Deferred logging-only correction, applied only after development has ended.

The learning reward stored in replay is already correct. The old info['reward']
duplicates its base loss in the display accumulator; excluding it leaves the
actual environment reward (including the failure penalty) as the logged value.
"""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import uuid

ROOT=Path(__file__).resolve().parents[1]
OLD_BLOCK="""            for key, item in info.items():
                key = 'mean_train_' + key
                stat_train[key] = stat_train.get(key, 0) + item
            stat_train['mean_train_reward'] += reward"""
NEW_BLOCK="""            for key, item in info.items():
                if key == 'reward':
                    continue  # actual reward below includes any failure penalty
                key = 'mean_train_' + key
                stat_train[key] = stat_train.get(key, 0) + item
            stat_train['mean_train_reward'] += reward"""


def patched_text(original):
    if original.count(OLD_BLOCK)!=1 or NEW_BLOCK in original:
        raise ValueError('logging migration requires the exact audited original block once')
    return original.replace(OLD_BLOCK,NEW_BLOCK,1)


def _digest(payload):
    return hashlib.sha256(payload).hexdigest()


def _publish(path, payload, *, replace=False):
    """Durable complete bytes before publishing; evidence is never overwritten."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    with temporary.open('xb') as stream:
        stream.write(payload);stream.flush();os.fsync(stream.fileno())
    try:
        if replace: os.replace(temporary,path)
        else: os.link(temporary,path)
    finally:
        if temporary.exists(): temporary.unlink()


def _publish_json(path,value):
    _publish(path,json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False).encode('utf-8'))


def patched_bytes(original):
    # Preserve original line endings; only the audited logging block may change.
    text=original.decode('utf-8')
    newline='\r\n' if '\r\n' in text else '\n'
    result=patched_text(text.replace('\r\n','\n'))
    return result.replace('\n',newline).encode('utf-8')


def _current_source():
    from experiments.revision_provenance import training_source_manifest
    return training_source_manifest()['source_sha256']


def _assert_quiescent_development():
    import psutil
    from experiments.revision_execution_status import execution_status
    state=execution_status()
    if state['counts']!={'completed':150}:
        raise ValueError('all 150 registered development runs must finish before source migration')
    for process in psutil.process_iter(['pid','cmdline','cwd']):
        try:
            command=' '.join(process.info['cmdline'] or []).replace('\\','/').lower()
            directory=(process.info['cwd'] or '').replace('\\','/').lower()
            if ('run_revision_training.py' in command or 'revision_count_training.py' in command) and (
                    str(ROOT).replace('\\','/').lower() in command or directory==str(ROOT).replace('\\','/').lower()):
                raise ValueError('training consumer remains active; do not mutate its source')
        except (psutil.AccessDenied,psutil.NoSuchProcess):
            continue


def inspect_migration(*, expected_source_sha256, evidence_path):
    """Validate old/new states without mutation, including the post-replace crash."""
    evidence_path=Path(evidence_path)
    intent_path=evidence_path.with_suffix('.intent.json')
    backup=evidence_path.with_suffix('.model_before.py')
    current=_current_source()
    if not intent_path.exists():
        if evidence_path.exists() or backup.exists() or current!=expected_source_sha256:
            raise ValueError('source/evidence cannot be adopted without the original migration intent')
        return {'state':'not_started','source':current}
    intent=json.loads(intent_path.read_text(encoding='utf-8'))
    path=ROOT/'models/model.py'
    if (intent.get('schema')!=1 or intent.get('training_source_before')!=expected_source_sha256 or
        intent.get('target')!=str(path.resolve()) or intent.get('backup')!=str(backup.resolve()) or
        intent.get('old_block')!=OLD_BLOCK or intent.get('new_block')!=NEW_BLOCK):
        raise ValueError('migration intent differs from the exact audited patch/source')
    if backup.exists():
        original=backup.read_bytes()
    elif current==expected_source_sha256:
        original=path.read_bytes()
    else:
        raise ValueError('changed source requires the intact original byte backup')
    after=dict(expected_source_sha256, **{'models/model.py':_digest(patched_bytes(original))})
    if (_digest(original)!=expected_source_sha256['models/model.py'] or
        intent.get('backup_sha256')!=_digest(original) or intent.get('training_source_after')!=after or
        current not in (expected_source_sha256,after)):
        raise ValueError('migration source/backup differs from recorded old/new hashes')
    record={'status':'applied_tests_required','changed_files':['models/model.py'],
            'learning_algorithm_changed':False,'failure_penalty_preserved':True,
            'development_raw_logs_preserved':True,'training_source_before':expected_source_sha256,
            'training_source_after':after,'old_block':OLD_BLOCK,'new_block':NEW_BLOCK,
            'backup':str(backup.resolve()),'backup_sha256':_digest(original),
            'intent_sha256':_digest(intent_path.read_bytes()),'schema':2}
    if evidence_path.exists():
        if current!=after or json.loads(evidence_path.read_text(encoding='utf-8'))!=record:
            raise ValueError('completed migration evidence or source changed')
        state='completed'
    else:
        state='source_replaced' if current==after else 'intent_recorded'
    return {'state':state,'source':current,'intent':intent,'record':record}


def apply_after_development(*, expected_source_sha256, evidence_path):
    """Idempotent, recoverable deferred migration; never mutate active training."""
    evidence_path=Path(evidence_path)
    status=inspect_migration(expected_source_sha256=expected_source_sha256,evidence_path=evidence_path)
    if status['state']=='completed': return status['record']
    path=ROOT/'models/model.py'
    backup=evidence_path.with_suffix('.model_before.py')
    intent_path=evidence_path.with_suffix('.intent.json')
    if status['state']!='source_replaced':
        _assert_quiescent_development()
    if status['state']=='not_started':
        original=path.read_bytes()
        if _digest(original)!=expected_source_sha256['models/model.py']:
            raise ValueError('model source changed before migration intent')
        after=dict(expected_source_sha256, **{'models/model.py':_digest(patched_bytes(original))})
        _publish_json(intent_path,{'schema':1,'target':str(path.resolve()),'backup':str(backup.resolve()),
            'backup_sha256':_digest(original),'training_source_before':expected_source_sha256,
            'training_source_after':after,'old_block':OLD_BLOCK,'new_block':NEW_BLOCK})
    status=inspect_migration(expected_source_sha256=expected_source_sha256,evidence_path=evidence_path)
    if not backup.exists():
        _publish(backup,path.read_bytes())
    if status['state']!='source_replaced':
        # Recheck the complete source immediately before atomic replacement.
        if _current_source()!=expected_source_sha256:
            raise ValueError('source changed during migration preparation')
        _publish(path,patched_bytes(backup.read_bytes()),replace=True)
    status=inspect_migration(expected_source_sha256=expected_source_sha256,evidence_path=evidence_path)
    if status['state']!='source_replaced':
        raise RuntimeError('atomic logging correction did not reach the recorded new source')
    record=status['record']
    _publish_json(evidence_path,record)
    return record
