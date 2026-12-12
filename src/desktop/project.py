"""Persistent, non-destructive collection assessment and selection."""
import json
import math
import os
import shutil
from collections import Counter, OrderedDict
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from .image_io import SUPPORTED, RAW, RAW_RENDER_PROFILE, is_raw, read_photo
from src.model_registry import QUICK_CULL_SIZE


def photo_entries(root, recursive):
    """Filter before statting; retain scandir's cached Windows file metadata."""
    pending, found = [root], []
    while pending:
        folder = pending.pop()
        try:
            with os.scandir(folder) as entries:
                for entry in entries:
                    if entry.is_dir(follow_symlinks=False):
                        if recursive and not os.path.isjunction(entry.path):
                            pending.append(Path(entry.path))
                    elif '.'+entry.name.rpartition('.')[2].lower() in SUPPORTED | RAW and entry.is_file():
                        path = Path(entry.path)
                        if path.resolve().is_relative_to(root):
                            found.append((path, entry.stat()))
        except OSError:
            if folder == root:
                raise
    return sorted(found, key=lambda item: item[0])


@dataclass
class Photo:
    relative: str
    size: int
    modified: int
    status: str = 'Pending'
    score: float = 0.0
    reasons: list = field(default_factory=list)
    override: str = ''
    must_include: bool = False
    signature: str = ''
    group: str = ''
    recycled: bool = False
    decision_source: str = 'rules'
    model_identifier: str = ''
    technical_score: float | None = None
    context_score: float | None = None
    creative_style: str = 'Unknown'
    creative_probability: float | None = None
    creative_override: str = ''
    photographic_profiles: list = field(default_factory=list)
    possible_creative: bool = False
    selection_choice: str = ''
    duplicate_features: dict = field(default_factory=dict)
    duplicate_group: str = ''
    duplicate_kind: str = ''
    duplicate_count: int = 0
    duplicate_best: bool = False
    burst_detail_score: float | None = None
    render_profile: str = ''
    review_reasons: list | None = None
    decision_threshold: float | None = None

    @property
    def borderline(self):
        return (not self.recycled and not self.override and self.status in ('Keep', 'Review')
                and self.decision_threshold is not None
                and abs(self.score - self.decision_threshold) <= 5)

    @property
    def duplicate_label(self):
        if not self.duplicate_group:
            return ''
        if self.duplicate_best:
            return f'Best of {self.duplicate_count}' if self.decision == 'Keep' else f'Best to inspect · {self.duplicate_count}'
        return f'Alternate · {self.duplicate_count} shots'

    @property
    def decision(self):
        return 'Recycled' if self.recycled else self.override or self.status

    @property
    def style_label(self):
        return self.creative_override or ("Possible creative" if self.possible_creative and
                                          self.creative_style == 'Unknown' else self.creative_style)

    @property
    def creative_keep(self):
        return self.decision == 'Keep' and self.style_label == 'Creative'


@dataclass
class Project:
    source: str
    target: int | None = None
    recursive: bool = True
    shot_type: str = 'auto'
    motion_intent: str = 'auto'
    style: str = 'Balanced'
    photos: list = field(default_factory=list)
    cleanup_history: list = field(default_factory=list)
    finished_at: str | None = None
    finish_summary: dict = field(default_factory=dict)
    assessment_signature: str = ''
    one_per_burst: bool = True
    quick_cull: bool = False

    def update_duplicate_groups(self):
        from .duplicates import group_photos
        group_photos(self.photos)
        self.duplicate_recommendations()

    def duplicate_recommendations(self):
        from .duplicates import quality_rank
        groups = {}
        for photo in self.photos:
            photo.duplicate_best = False
            if photo.duplicate_group and not photo.recycled and photo.status in ('Keep','Review'):
                groups.setdefault(photo.duplicate_group, []).append(photo)
        groups = {key: members for key,members in groups.items() if len(members)>1}
        for members in groups.values():
            candidates = [p for p in members if p.decision != 'Excluded' and
                          (p.selection_choice != 'exclude' or p.must_include)]
            if candidates:
                min(candidates,key=quality_rank).duplicate_best = True
        return groups

    def duplicates_pending(self):
        from .duplicates import VERSION
        return any(not p.recycled and p.status in ('Keep','Review') and
                   p.duplicate_features.get('version') != VERSION for p in self.photos)

    def choose_burst_photo(self, relative):
        """Explicitly replace this burst's delivery choice, never its source files."""
        photo = next((p for p in self.photos if p.relative == relative),None)
        groups = self.duplicate_recommendations()
        members = groups.get(photo.duplicate_group,[]) if photo else []
        if not members:
            raise ValueError('This photo has no duplicate/burst group.')
        if any(p.must_include and p is not photo for p in members):
            raise ValueError('Unprotect the other burst photo before replacing it, or add this photo separately.')
        old = [(p,p.override,p.selection_choice) for p in members]
        try:
            for member in members:
                if member is not photo:
                    member.selection_choice = 'exclude'
            self.choose_photo(relative,True)
        except Exception:
            for member,override,choice in old:
                member.override,member.selection_choice = override,choice
            raise

    def prepare_assessment(self, signature):
        """Refresh old engine results while retaining human overrides/protection."""
        if self.assessment_signature != signature:
            for photo in self.photos:
                if not photo.recycled and photo.status in ('Keep', 'Review', 'Error', 'Pending'):
                    photo.status, photo.score, photo.reasons = 'Pending', 0., []
                    photo.review_reasons = None
                    photo.decision_threshold = None
                    photo.decision_source, photo.model_identifier = '', ''
                    photo.technical_score = photo.context_score = photo.creative_probability = None
                    photo.creative_style = 'Unknown'
                    photo.photographic_profiles = []
                    photo.possible_creative = False
            self.finished_at, self.finish_summary = None, {}
            self.assessment_signature = signature

    def summary(self):
        active = [photo for photo in self.photos if not photo.recycled]
        return {
            'source': self.source,
            'remaining': len(active),
            'selected': len(self.selection()),
            'review': sum(photo.decision in ('Review', 'Error', 'Unsupported') for photo in active),
            'pending': sum(photo.status == 'Pending' for photo in active),
            'marked': sum(photo.decision == 'Excluded' for photo in active),
            'recycled': sum(photo.recycled for photo in self.photos),
            'target': self.target,
            'creative_keeps': sum(photo.creative_keep for photo in active),
            'duplicate_groups': len(self.duplicate_recommendations()),
        }

    def finish(self, path):
        """Save a named project, honestly distinguishing partial and finished work."""
        from datetime import datetime, timezone
        path = Path(path)
        source = Path(self.source).resolve()
        if path.absolute().is_relative_to(source) or path.resolve().is_relative_to(source):
            raise ValueError('Save the project file outside the photo folder.')
        summary = self.summary()
        summary['project_file'] = str(path.resolve())
        summary['saved_at'] = datetime.now(timezone.utc).isoformat()
        old_finished, old_summary = self.finished_at, self.finish_summary
        self.finished_at = summary['saved_at'] if summary['pending'] == 0 else None
        self.finish_summary = summary
        try:
            self.save(path)
        except BaseException:
            self.finished_at, self.finish_summary = old_finished, old_summary
            raise
        return summary

    def save(self, path):
        self.duplicate_recommendations()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + '.tmp')
        # JSON already traverses lists/dicts. Avoid asdict's redundant recursive
        # deepcopy of every fingerprint and cleanup record on each checkpoint.
        record = {item.name: getattr(self, item.name) for item in fields(self) if item.name != 'photos'}
        names = tuple(item.name for item in fields(Photo))
        record['photos'] = [{name: getattr(photo, name) for name in names} for photo in self.photos]
        temporary.write_text(json.dumps(record, separators=(',', ':')), encoding='utf-8')
        temporary.replace(path)

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        data['photos'] = [Photo(**p) for p in data['photos']]
        return cls(**data)

    def path_for(self, photo):
        root = Path(self.source).resolve()
        path = (root / photo.relative).resolve()
        if not path.is_relative_to(root):
            raise ValueError('Photo path is outside the selected folder.')
        return path

    def scan(self):
        root = Path(self.source).resolve(strict=True)
        if not root.is_dir():
            raise ValueError('Select a folder.')
        old = {p.relative: p for p in self.photos}
        photos = []
        for path, stat in photo_entries(root, self.recursive):
            relative = path.relative_to(root).as_posix()
            previous = old.get(relative)
            if previous and (previous.size, previous.modified) == (stat.st_size, stat.st_mtime_ns):
                previous.recycled = False  # A photo restored from the Recycle Bin.
                if is_raw(path) and (previous.status == 'Unsupported' or
                        previous.status in ('Keep', 'Review', 'Error') and previous.render_profile != RAW_RENDER_PROFILE):
                    previous.status, previous.score, previous.reasons = 'Pending', 0., []
                    previous.review_reasons = None
                    previous.decision_threshold = None
                    previous.duplicate_features = {}
                    previous.signature = previous.group = ''
                    previous.decision_source = previous.model_identifier = ''
                    previous.technical_score = previous.context_score = previous.creative_probability = None
                    previous.creative_style = 'Unknown'
                    previous.photographic_profiles = []
                    previous.possible_creative = False
                    previous.burst_detail_score = None
                photos.append(previous)
            else:
                photo = Photo(relative, stat.st_size, stat.st_mtime_ns)
                photos.append(photo)
        found = {p.relative for p in photos}
        photos.extend(p for p in old.values() if p.recycled and p.relative not in found)
        self.photos = photos
        self.update_duplicate_groups()

    def selection(self):
        from .duplicates import quality_rank
        self.duplicate_recommendations()
        if self.target is not None and (type(self.target) is not int or self.target < 1):
            raise ValueError('Target must be at least one.')
        eligible = [p for p in self.photos if p.decision == 'Keep' and p.status in ('Keep', 'Review')
                    and (p.selection_choice != 'exclude' or p.must_include)]
        pinned = sorted([p for p in eligible if p.must_include or p.selection_choice == 'include'], key=lambda p: p.relative)
        if self.target is not None and len(pinned) > self.target:
            raise ValueError('Must-include or explicitly chosen count exceeds the target. Increase the target or remove a chosen photo.')
        pinned_names = {p.relative for p in pinned}
        candidates = sorted([p for p in eligible if p.relative not in pinned_names], key=lambda p: (-p.score, p.relative))
        if self.one_per_burst:
            occupied = {p.duplicate_group for p in pinned if p.duplicate_group}
            best = {}
            for photo in candidates:
                if photo.duplicate_group and photo.duplicate_group not in occupied:
                    current = best.get(photo.duplicate_group)
                    if current is None or quality_rank(photo) < quality_rank(current):
                        best[photo.duplicate_group] = photo
            candidates = [p for p in candidates if not p.duplicate_group or best.get(p.duplicate_group) is p]
        if self.style == 'Balanced':
            seen = {p.group for p in pinned if p.group}
            first, remaining = [], []
            for photo in candidates:
                if photo.group and photo.group in seen:
                    remaining.append(photo)
                else:
                    first.append(photo)
                    seen.add(photo.group)
            candidates = first + remaining
        if self.target is None:
            return pinned + candidates
        return pinned + candidates[:max(0, self.target - len(pinned))]

    def choose_photo(self, relative, include):
        """Edit delivery membership independently of the original AI assessment."""
        photo = next((p for p in self.photos if p.relative == relative), None)
        if not photo or photo.recycled or photo.status not in ('Keep', 'Review'):
            raise ValueError('Analyze a readable photo before choosing it for delivery.')
        if not include and photo.must_include:
            raise ValueError('Unprotect this photo before removing it from the chosen set.')
        old = photo.override, photo.selection_choice
        photo.selection_choice = 'include' if include else 'exclude'
        if include:
            photo.override = 'Keep'
        try:
            self.selection()
        except ValueError:
            photo.override, photo.selection_choice = old
            raise

    def finalization_plan(self):
        """Explicit folder cleanup plan; creation never marks or moves files."""
        if any(p.status == 'Pending' and not p.recycled for p in self.photos):
            raise ValueError('Finish analysis before finalizing the folder.')
        chosen = self.selection()
        names = {p.relative for p in chosen}
        outside = [p for p in self.photos if not p.recycled and p.relative not in names]
        removable = [p for p in outside if not p.must_include and p.status in ('Keep', 'Review')]
        removable_names = {p.relative for p in removable}
        retained = [p for p in outside if p.relative not in removable_names]
        return {'chosen': chosen, 'remove': removable, 'retained': retained}

    def cleanup_candidates(self):
        """Suggestions only; explicit approval is required separately."""
        selected = {photo.relative for photo in self.selection()}
        return [photo for photo in self.photos if not photo.recycled and not photo.must_include and (
            photo.override == 'Excluded' or (photo.style_label != 'Creative' and not photo.possible_creative) and (
                photo.decision == 'Review' or
                (self.target is not None or self.one_per_burst and photo.duplicate_group) and
                photo.decision == 'Keep' and photo.relative not in selected))]

    def checked_cleanup_path(self, photo):
        relative = Path(photo.relative)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Cleanup paths must be relative to the selected folder.')
        root = Path(self.source).resolve(strict=True)
        lexical = root / relative
        path = self.path_for(photo)
        if os.path.normcase(str(lexical)) != os.path.normcase(str(path)) or lexical.is_symlink():
            raise ValueError(f'Cleanup does not follow links or junctions: {photo.relative}')
        stat = path.stat()
        if not path.is_file() or (stat.st_size, stat.st_mtime_ns) != (photo.size, photo.modified):
            raise ValueError(f'Source changed; rescan before cleanup: {photo.relative}')
        return path

    def recycle(self, approved, project_file, trash=None, stop=None, progress=None):
        """Recycle only the exact explicitly marked list, with a durable audit trail."""
        from datetime import datetime, timezone
        from uuid import uuid4
        if not approved or len(set(approved)) != len(approved):
            raise ValueError('Select a nonempty list of distinct photos for removal.')
        if any(photo.status == 'Pending' and not photo.recycled for photo in self.photos):
            raise ValueError('Finish photo analysis before cleaning the folder.')
        root = Path(self.source).resolve(strict=True)
        if Path(project_file).absolute().is_relative_to(root) or Path(project_file).resolve().is_relative_to(root):
            raise ValueError('Save the project outside the source folder before cleanup.')
        indexed = {photo.relative: photo for photo in self.photos}
        photos = []
        for relative in approved:
            photo = indexed.get(relative)
            if not photo or photo.recycled or photo.override != 'Excluded' or photo.must_include:
                raise ValueError(f'Photo is not explicitly marked for removal: {relative}')
            self.checked_cleanup_path(photo)
            photos.append(photo)
        if trash is None:
            from .recycle import recycle_file
            trash = recycle_file
        operation = {'id': str(uuid4()), 'source': str(root),
                     'started': datetime.now(timezone.utc).isoformat(),
                     'files': [{'relative': p.relative, 'size': p.size, 'modified': p.modified,
                                'outcome': 'queued'} for p in photos]}
        self.cleanup_history.append(operation)
        self.save(project_file)  # Failure here must prevent all source changes.
        report = {'recycled': [], 'errors': {}, 'cancelled': False}
        for photo, record in zip(photos, operation['files']):
            if stop is not None and stop.is_set():
                report['cancelled'] = True
                break
            try:
                path = self.checked_cleanup_path(photo)
                record['outcome'] = 'moving'
                self.save(project_file)
                trash(path)
                if os.path.lexists(path):
                    raise OSError('The file is still present after the Recycle Bin operation.')
                photo.recycled = True
                record['outcome'] = 'recycled'
                report['recycled'].append(photo.relative)
            except Exception as exc:
                record.update(outcome='error', error=str(exc))
                report['errors'][photo.relative] = str(exc)
                break
            finally:
                self.save(project_file)
            if progress is not None:
                progress(len(report['recycled']), len(photos))
        for record in operation['files']:
            if record['outcome'] == 'queued':
                record['outcome'] = 'not_attempted'
        self.update_duplicate_groups()
        self.save(project_file)
        return report

    def _read_assessment_input(self, photo):
        import hashlib
        from .duplicates import capture_metadata

        path = self.path_for(photo)
        original = path.stat()
        image = read_photo(path, size=(QUICK_CULL_SIZE,)*2 if self.quick_cull else None)
        with path.open('rb') as handle:
            digest = hashlib.file_digest(handle, 'sha256').hexdigest()
        current = path.stat()
        if (current.st_size, current.st_mtime_ns) != (original.st_size, original.st_mtime_ns):
            raise ValueError('Source changed during decoding. Rescan before assessing this photo.')
        return image, capture_metadata(image.getexif()), digest

    def _assessment_inputs(self, stop, prefetch):
        pending = (photo for photo in self.photos if not photo.recycled and photo.status == 'Pending')
        if not prefetch:
            for photo in pending:
                yield photo, None
            return

        from concurrent.futures import ThreadPoolExecutor

        # One reader overlaps disk, RAW decoding and hashing with inference.
        # At most the current photo and one read-ahead photo are in memory.
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix='photo-reader') as reader:
            photo = next(pending, None)
            if photo is None or stop.is_set():
                return
            future = reader.submit(self._read_assessment_input, photo)
            while photo is not None and not stop.is_set():
                next_photo = next(pending, None)
                upcoming = reader.submit(self._read_assessment_input, next_photo) if next_photo else None
                yield photo, future
                photo, future = next_photo, upcoming
            if future is not None:
                future.cancel()

    def analyze(self, pipeline, config, stop, progress, before_photo=None, *, prefetch=False):
        """Called by a worker. Completed records can be saved after each callback."""
        sizes = Counter(photo.size for photo in self.photos if photo.status == 'Pending' and not photo.recycled)
        assessments = OrderedDict()
        for photo, pending_input in self._assessment_inputs(stop, prefetch):
            if stop.is_set():
                break
            if before_photo is not None:
                before_photo(photo)
            image = None
            try:
                path = self.path_for(photo)
                photo.render_profile = RAW_RENDER_PROFILE if is_raw(path) else ''
                image, metadata, digest = (pending_input.result() if pending_input is not None
                                           else self._read_assessment_input(photo))
                # Identical source bytes decoded by the same format share all
                # model inputs. Keep reuse local to this run and bound memory.
                key = (path.suffix.lower(), digest)
                result = assessments.get(key) if sizes[photo.size] > 1 else None
                if result is None:
                    result = pipeline.run(image, config)
                if not math.isfinite(result.unified_score):
                    raise ValueError('Assessment returned an invalid score.')
                localization = getattr(result, 'localization', {})
                if (sizes[photo.size] > 1 and localization.get('person_detector_status') != 'failed'
                        and localization.get('face_detector_status') != 'failed'):
                    assessments[key] = result
                    assessments.move_to_end(key)
                    if len(assessments) > 32:
                        assessments.popitem(last=False)
                photo.score = float(result.unified_score)
                photo.status = result.classification
                photo.decision_source = getattr(result, 'decision_source', 'rules')
                photo.decision_threshold = getattr(result, 'decision_threshold', None)
                photo.model_identifier = getattr(result, 'model_identifier', '')
                photo.technical_score = getattr(result, 's_local', None)
                photo.context_score = getattr(result, 's_global', None)
                photo.creative_style = getattr(result, 'creative_style', 'Unknown')
                photo.creative_probability = getattr(result, 'creative_probability', None)
                photo.photographic_profiles = list(getattr(result, 'photographic_profiles', []))
                photo.possible_creative = getattr(result, 'possible_creative', False)
                photo.review_reasons = list(result.review_reasons)
                self._apply_creative_review(photo, result, config)
                if photo.status == 'Review' and not photo.review_reasons:
                    photo.review_reasons = ['The combined assessment is below the Keep threshold; inspect focus, exposure, and contrast.']
                photo.reasons = list(photo.review_reasons)
                photo.reasons.extend(getattr(result, 'assessment_notes', []))
                if photo.decision_source == 'learned_creative_keep':
                    photo.reasons.append('The technical checks flagged this photo. The trained classifier rated it Creative and suitable to Keep.')
                if self.quick_cull:
                    photo.reasons.append('Quick cull uses a reduced rendering. Inspect critical focus at 100% or reassess at full resolution.')
                if is_raw(path):
                    photo.reasons.append('RAW assessment uses a neutral rendering without automatic brightening. Lightroom/XMP edits are not applied.')
                    if getattr(result, 'local_features', {}).get('raw_focus_gain', 1.) > 1:
                        photo.reasons.append('RAW focus was compared across neutral and lifted views. Exposure and clipping measurements use the neutral view.')
                if getattr(result, 'probability_keep', None) is not None:
                    photo.reasons.append(f'Learned Keep score: {result.unified_score:.1f}/100; threshold: {result.decision_threshold:.1f}.')
                if photo.status == 'Review' and not photo.reasons:
                    photo.reasons = ['Quality score is below the Keep threshold.']
                self.describe_duplicates(photo,image,metadata,localization,file_sha256=digest)
                records = getattr(result,'local_features',{}).get('subject_metrics',[])
                details = [r['local_technical_score'] for r in records if r.get('face_assessable')]
                photo.burst_detail_score = min(details) if details else photo.technical_score
                photo.group = photo.relative
            except Exception as exc:
                photo.status = 'Error'
                photo.reasons = [str(exc)]
                photo.review_reasons = [str(exc)]
            finally:
                if image is not None:
                    image.close()
            progress(photo)
        self.update_duplicate_groups()

    @staticmethod
    def _apply_creative_review(photo, result, config):
        """Preserve the technical baseline and let the model rescue creative shots."""
        if not photo.decision_source.startswith('learned_') or getattr(result, 'rule_score', None) is None:
            return
        from src.quality_policy import apply_policy

        context = result.assessment_context
        _, _, _, reasons = apply_policy(result.base_score, result.localization, result.local_features, context, config)
        raw_detail = context.get('raw_shadow_detail')
        if (raw_detail and raw_detail['dark_regions'] > raw_detail['usable_regions']
                and not context.get('silhouette_supported')):
            reasons.append('Some dark RAW regions have limited detail after lifting. Inspect focus and exposure at 100%.')

        technical_keep = result.rule_score >= config.threshold and not reasons
        if not technical_keep and result.classification == 'Keep' and photo.creative_style == 'Creative':
            photo.decision_source = 'learned_creative_keep'
            return

        photo.status = 'Keep' if technical_keep else 'Review'
        photo.score = result.rule_score
        photo.decision_threshold = config.threshold
        photo.decision_source = 'rules'
        if not technical_keep and result.decision_source == 'learned_with_evidence_check':
            reasons.extend(result.review_reasons)
        photo.review_reasons = list(dict.fromkeys(reasons))

    def describe_duplicates(self, photo, image, metadata, localization=None, *, file_sha256=None):
        import hashlib
        from .duplicates import describe
        if file_sha256 is None:
            with self.path_for(photo).open('rb') as handle:
                file_sha256 = hashlib.file_digest(handle,'sha256').hexdigest()
        photo.duplicate_features = describe(image, localization, metadata, file_sha256,
                                           full_pixels=not self.quick_cull)
        photo.signature = photo.duplicate_features['phash']

    def refresh_duplicate_fingerprints(self, progress=None, before_photo=None):
        """Upgrade saved assessments without rerunning their quality models."""
        from .duplicates import VERSION
        for photo in self.photos:
            if photo.recycled or photo.status not in ('Keep','Review') or photo.duplicate_features.get('version') == VERSION:
                continue
            if before_photo:
                before_photo(photo)
            try:
                image, metadata, digest = self._read_assessment_input(photo)
                with image:
                    self.describe_duplicates(photo, image, metadata, file_sha256=digest)
            except (OSError,ValueError) as exc:
                photo.reasons.append(f'Duplicate comparison unavailable: {exc}')
            if progress:
                progress(photo)
        self.update_duplicate_groups()

    def export(self, destination):
        """Create a new export folder exclusively; never overwrite or move originals."""
        selected = self.selection()
        if not selected:
            raise ValueError('There are no selected photos to export.')
        destination = Path(destination).resolve()
        source = Path(self.source).resolve()
        if destination == source or destination.is_relative_to(source):
            raise ValueError('Choose an export folder outside the source folder.')
        # Validate the complete selection before copying anything.
        for photo in selected:
            stat = self.path_for(photo).stat()
            if (stat.st_size, stat.st_mtime_ns) != (photo.size, photo.modified):
                raise ValueError(f'Source changed; rescan before export: {photo.relative}')
        destination.mkdir(parents=True, exist_ok=False)
        for photo in selected:
            target = destination / 'photos' / photo.relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with self.path_for(photo).open('rb') as reader, target.open('xb') as writer:
                shutil.copyfileobj(reader, writer)
        (destination / '_selection.json').write_text(json.dumps({
            'requested': self.target, 'exported': len(selected),
            'photos': [asdict(p) for p in selected],
        }, indent=2), encoding='utf-8')
        return len(selected)
