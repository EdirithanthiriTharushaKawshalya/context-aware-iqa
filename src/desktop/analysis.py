"""Killable inference worker. Only the desktop parent writes project files."""
import multiprocessing
import threading
from dataclasses import asdict

from .project import Photo, Project
from src.model_registry import engine_signature


def assessment_signature(project):
    signature = engine_signature(project.shot_type, project.motion_intent, quick_cull=project.quick_cull)
    return f'{signature}:desktop-review-v2'


def configure_analysis_runtime():
    import os
    import torch

    # Leave CPU time for photo decoding and the desktop UI. The tested build
    # uses CPU inference; CUDA-enabled installations retain automatic GPU use.
    cores = getattr(os, 'process_cpu_count', os.cpu_count)() or 1
    torch.set_num_threads(min(torch.get_num_threads(), 4, max(1, cores - 1)))
    try:
        import cv2
        cv2.setNumThreads(1)
    except ImportError:
        pass  # Face detection is optional.


def create_analysis_pipeline(shot_type="auto"):
    import torch
    from src.pipeline import Phase4Pipeline
    from src.semantic_localizer import SemanticLocalizer
    from .raw_quality import RawAwareLocalizer

    configure_analysis_runtime()
    localizer = SemanticLocalizer(channels_last=torch.backends.mkldnn.is_available()
                                  or torch.cuda.is_available(),
                                  adaptive_face_size=not torch.cuda.is_available() and shot_type in ('auto', 'candid'))
    return Phase4Pipeline(localizer=RawAwareLocalizer(localizer))


def assess_project(connection, data):
    """Spawn entry point: no Tk objects, filesystem writes, or shared models."""
    try:
        data['photos'] = [Photo(**photo) for photo in data['photos']]
        project = Project(**data)
        connection.send(('stage', 'Scanning for new or changed photos…'))
        project.scan()
        project.prepare_assessment(assessment_signature(project))
        connection.send(('engine_inventory', {'signature': project.assessment_signature,
                                              'photos': [asdict(photo) for photo in project.photos]}))
        if any(photo.status == 'Pending' and not photo.recycled for photo in project.photos):
            connection.send(('stage', 'Loading assessment engine…'))
            from src.pipeline import PipelineConfig
            connection.send(('stage', 'Initializing models. First use may download weights; Pause can cancel startup.'))
            pipeline = create_analysis_pipeline(project.shot_type)
            config = PipelineConfig(shot_type=project.shot_type, motion_intent=project.motion_intent)
            project.analyze(
                pipeline, config, threading.Event(),
                lambda photo: connection.send(('photo', asdict(photo))),
                before_photo=lambda photo: connection.send(('stage', f'Assessing {photo.relative}…')),
                prefetch=True,
            )
        connection.send(('stage', 'Finding exact copies and similar burst shots…'))
        project.refresh_duplicate_fingerprints(
            progress=lambda photo: connection.send(('photo',asdict(photo))),
            before_photo=lambda photo: connection.send(('stage',f'Checking duplicates: {photo.relative}…')))
        connection.send(('inventory',[asdict(photo) for photo in project.photos]))
        connection.send(('done', 'Analysis complete. Duplicate/burst recommendations are ready.'))
    except Exception as exc:
        connection.send(('error', str(exc)))
    finally:
        connection.close()


class AnalysisSession:
    """Parent-side process owner; stopping never waits for model inference."""
    def __init__(self, project, target=assess_project):
        context = multiprocessing.get_context('spawn')
        self.receiver, sender = context.Pipe(duplex=False)
        self.process = context.Process(target=target, args=(sender, asdict(project)), daemon=True)
        self.cancelled = False
        self.eof = False
        try:
            self.process.start()
        except BaseException:
            self.receiver.close()
            sender.close()
            raise
        sender.close()

    def drain(self):
        messages = []
        while not self.eof:
            try:
                if not self.receiver.poll():
                    break
                messages.append(self.receiver.recv())
            except (EOFError, OSError):
                self.eof = True
        return messages

    def pause(self):
        self.cancelled = True
        if self.process.is_alive():
            self.process.terminate()

    @property
    def alive(self):
        return self.process.is_alive()

    def close(self):
        if self.process.is_alive():
            self.process.terminate()
        self.process.join(timeout=0.2)
        self.receiver.close()
