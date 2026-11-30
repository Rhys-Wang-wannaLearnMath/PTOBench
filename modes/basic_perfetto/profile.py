"""Integrity-checked access to completed combined Profiles in the current Session."""
from dataclasses import dataclass
import fnmatch
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import stat


class ProfileRefError(ValueError):
    """A Profile event or indexed archive cannot be safely selected."""


@dataclass(frozen=True)
class ArtifactRead:
    path: str
    status: str
    sha256: str | None = None
    data: bytes | None = None
    error: str | None = None


class ProfileArchive:
    def __init__(self, root: Path, session: dict, event: dict, protected_entries: dict):
        self.root = root
        self.event_seq = event['seq']
        self.artifact_root = _safe_member(root, event['profile_artifacts_path'], directory=True)
        index_path = _safe_member(root, event['artifact_index'], directory=False)
        try:
            index_path.relative_to(self.artifact_root)
        except ValueError as error:
            raise ProfileRefError('artifact index is outside the selected artifact root') from error
        index = _read_json(index_path, 'artifact index')
        if type(index.get('event_seq')) is not int or index['event_seq'] != self.event_seq:
            raise ProfileRefError('artifact index does not match the selected Profile event')
        files = index.get('files')
        if not isinstance(files, list):
            raise ProfileRefError('artifact index has no file list')
        self._entries = {}
        for item in files:
            if not isinstance(item, dict) or not isinstance(item.get('path'), str):
                raise ProfileRefError('artifact index has an invalid entry')
            relative = _safe_relative(item['path'], 'artifact path')
            if relative in self._entries:
                raise ProfileRefError('artifact index has duplicate paths')
            self._entries[relative] = item

        try:
            index_relative = index_path.relative_to(self.artifact_root).as_posix()
        except ValueError as error:
            raise ProfileRefError('artifact index is outside the selected artifact root') from error
        _verify_protected(index_path, index_relative, protected_entries, 'artifact index')
        candidate_hash = event.get('content_sha256')
        if not isinstance(candidate_hash, str) or not re.fullmatch(r'[0-9a-f]{64}', candidate_hash):
            raise ProfileRefError('Profile has no valid Candidate digest')
        case_id = _event_case(event) or session['case_id']
        self.identity = {
            'session_id': session['session_id'],
            'event_seq': self.event_seq,
            'event_id': f"{session['session_id']}:{self.event_seq}",
            'case_id': case_id,
            'candidate_sha256': candidate_hash,
            'mode': 'combined',
        }
        self._protected_entries = protected_entries
        self._cache = {}

    def artifact_paths(self, pattern: str) -> list[str]:
        if not isinstance(pattern, str) or not pattern:
            raise ProfileRefError('artifact selector must be nonempty text')
        return sorted(path for path in self._entries
                      if fnmatch.fnmatchcase(PurePosixPath(path).name, pattern))

    def read(self, relative_path: str) -> ArtifactRead:
        relative = _safe_relative(relative_path, 'artifact path')
        if relative in self._cache:
            return self._cache[relative]
        item = self._entries.get(relative)
        if item is None:
            result = ArtifactRead(relative, 'missing')
        else:
            expected = item.get('sha256')
            protected = self._protected_entries.get(relative)
            if (item.get('kind') != 'file' or not isinstance(expected, str)
                    or not re.fullmatch(r'[0-9a-f]{64}', expected)
                    or not isinstance(protected, dict) or protected.get('kind') != 'file'
                    or protected.get('sha256') != expected):
                result = ArtifactRead(relative, 'invalid_data', error='artifact index and protection manifest disagree')
            else:
                try:
                    path = _safe_member(self.artifact_root, relative, directory=False)
                    data = path.read_bytes()
                except (OSError, ProfileRefError) as error:
                    result = ArtifactRead(relative, 'invalid_data', error=f'archived artifact unavailable: {type(error).__name__}')
                else:
                    actual = hashlib.sha256(data).hexdigest()
                    if actual != expected:
                        result = ArtifactRead(relative, 'invalid_data', actual, error='archived artifact hash mismatch')
                    elif not data:
                        result = ArtifactRead(relative, 'empty', actual, data, 'archived artifact is empty')
                    else:
                        result = ArtifactRead(relative, 'present', actual, data)
        self._cache[relative] = result
        return result


def resolve_profile(session_root: str | Path, profile_id: str | None = None,
                    *, case_id: str | None = None) -> ProfileArchive:
    root = _session_directory(session_root)
    session = _read_json(root / 'session.json', 'Session metadata')
    session_id, current_case = session.get('session_id'), session.get('case_id')
    if not isinstance(session_id, str) or not session_id or not isinstance(current_case, str) or not current_case:
        raise ProfileRefError('Session metadata has no valid identity')
    recorded_root = session.get('session_root')
    if recorded_root is not None and _absolute_root(recorded_root) != root:
        raise ProfileRefError('Session metadata points to a different Session root')
    if case_id is not None and case_id != current_case:
        raise ProfileRefError('requested Case does not match the current Session')

    protection = _read_json(root / 'protection/manifest.json', 'protection manifest')
    roots = protection.get('roots')
    if not isinstance(roots, dict):
        raise ProfileRefError('protection manifest has no root mapping')
    _verify_session_file(root / 'session.json', '', roots, 'session')
    _verify_session_file(root / 'events.jsonl', '', roots, 'events')
    events = _read_events(root / 'events.jsonl')

    explicit_seq = None
    if profile_id is not None:
        prefix = session_id + ':'
        if not isinstance(profile_id, str) or not profile_id.startswith(prefix):
            raise ProfileRefError('profile must be a current Session event ID')
        sequence = profile_id[len(prefix):]
        if not sequence.isascii() or not sequence.isdigit() or int(sequence) < 1:
            raise ProfileRefError('profile event sequence is invalid')
        explicit_seq = int(sequence)
        candidates = [event for event in events if type(event.get('seq')) is int and event['seq'] == explicit_seq]
        if len(candidates) != 1:
            raise ProfileRefError('selected Profile event is missing or ambiguous')
    else:
        candidates = sorted((event for event in events if type(event.get('seq')) is int),
                            key=lambda event: event['seq'], reverse=True)

    for event in candidates:
        if not _eligible(event, current_case):
            if explicit_seq is not None:
                raise ProfileRefError('selected event is not a completed combined Profile for this Case')
            continue
        event_case = _event_case(event)
        if event_case is not None and event_case != current_case:
            if explicit_seq is not None:
                raise ProfileRefError('selected Profile belongs to a different Case')
            continue
        artifact_entries = roots.get(f"action_artifacts_{event['seq']}")
        protected_entries = artifact_entries.get('entries') if isinstance(artifact_entries, dict) else None
        if not isinstance(protected_entries, dict) or not protected_entries:
            if explicit_seq is not None:
                raise ProfileRefError('selected Profile artifacts are not protected')
            continue
        try:
            archive = ProfileArchive(root, session, event, protected_entries)
        except ProfileRefError:
            if explicit_seq is not None:
                raise
            continue
        if archive.identity['case_id'] != current_case:
            if explicit_seq is not None:
                raise ProfileRefError('selected Profile belongs to a different Case')
            continue
        return archive
    raise ProfileRefError('no authorized completed combined Profile exists in this Session')


def _eligible(event: dict, case_id: str) -> bool:
    return (event.get('action') == 'profile' and event.get('mode') == 'combined'
            and event.get('state') == 'completed' and event.get('integrity_passed') is True
            and (_event_case(event) in (None, case_id)))


def _event_case(event: dict):
    result = event.get('result')
    return event.get('case_id') or (result.get('case_id') if isinstance(result, dict) else None)


def _session_directory(value: str | Path) -> Path:
    try:
        original = Path(value)
        if stat.S_ISLNK(original.lstat().st_mode) or not stat.S_ISDIR(original.lstat().st_mode):
            raise ProfileRefError('Session root must be a real directory')
        return original.resolve(strict=True)
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        if isinstance(error, ProfileRefError):
            raise
        raise ProfileRefError('cannot resolve Session root') from error


def _absolute_root(value) -> Path | None:
    if not isinstance(value, str):
        return None
    try:
        return Path(value).resolve(strict=True)
    except (OSError, RuntimeError, ValueError):
        return None


def _safe_relative(value: str, label: str) -> str:
    if not isinstance(value, str):
        raise ProfileRefError(f'{label} must be text')
    path = PurePosixPath(value)
    if path.is_absolute() or not path.parts or any(part in ('', '.', '..') for part in path.parts):
        raise ProfileRefError(f'unsafe {label}')
    return path.as_posix()


def _safe_member(root: Path, relative: str, *, directory: bool) -> Path:
    parts = PurePosixPath(_safe_relative(relative, 'archive path')).parts
    current = root
    try:
        for index, part in enumerate(parts):
            current = current / part
            metadata = current.lstat()
            if stat.S_ISLNK(metadata.st_mode):
                raise ProfileRefError('archive contains a symbolic link')
            is_last = index == len(parts) - 1
            if is_last and (stat.S_ISDIR(metadata.st_mode) != directory):
                raise ProfileRefError('archive path has an unexpected file type')
            if not is_last and not stat.S_ISDIR(metadata.st_mode):
                raise ProfileRefError('archive parent is not a directory')
        current.resolve(strict=True).relative_to(root.resolve(strict=True))
        return current
    except ProfileRefError:
        raise
    except (OSError, RuntimeError, ValueError) as error:
        raise ProfileRefError('archive path is missing or unsafe') from error


def _read_json(path: Path, label: str) -> dict:
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ProfileRefError(f'cannot read {label}') from error
    if not isinstance(value, dict):
        raise ProfileRefError(f'{label} must be an object')
    return value


def _read_events(path: Path) -> list[dict]:
    try:
        rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ProfileRefError('cannot read Session event ledger') from error
    if any(not isinstance(row, dict) for row in rows):
        raise ProfileRefError('Session event ledger contains an invalid record')
    return rows


def _verify_session_file(path: Path, relative: str, roots: dict, label: str):
    record = roots.get(label)
    entries = record.get('entries') if isinstance(record, dict) else None
    item = entries.get(relative) if isinstance(entries, dict) else None
    if not isinstance(item, dict) or item.get('kind') != 'file':
        raise ProfileRefError(f'{label} is not protected')
    try:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as error:
        raise ProfileRefError(f'cannot read protected {label}') from error
    if digest != item.get('sha256'):
        raise ProfileRefError(f'protected {label} hash mismatch')


def _verify_protected(path: Path, relative: str, entries: dict, label: str):
    item = entries.get(relative)
    if not isinstance(item, dict) or item.get('kind') != 'file':
        raise ProfileRefError(f'{label} is not listed in the protection manifest')
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != item.get('sha256'):
        raise ProfileRefError(f'{label} hash mismatch')
